"""Serve a LeRobot PI0.5 checkpoint using the CR1 WebSocket protocol."""

import argparse
import logging
from pathlib import Path

from openpi_client import msgpack_numpy
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

import numpy as np
import torch
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from safetensors.torch import load_model

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import processor_pi05  # noqa: F401 - registers the PI0.5 processor
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

CAMERA_MAP = {
    "cam_high": "observation.images.base_0_rgb",
    "cam_left_wrist": "observation.images.left_wrist_0_rgb",
    "cam_right_wrist": "observation.images.right_wrist_0_rgb",
}
IMAGE_SHAPE = (3, 224, 224)
STATE_DIM = 16
ACTION_SHAPE = (50, 16)
DEFAULT_PROMPT = "Flatten and fold the cloth."


class Cr1LeRobotPolicy:
    def __init__(self, policy, preprocessor, postprocessor, default_prompt):
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.default_prompt = default_prompt
        self.metadata = {
            "protocol": "cr1-pi05-v1",
            "camera_names": list(CAMERA_MAP),
            "state_dim": STATE_DIM,
            "action_horizon": ACTION_SHAPE[0],
            "action_dim": ACTION_SHAPE[1],
            "ready_gate_query_enabled": False,
            "cr1_execution_mode": "synchronous",
            "cr1_initial_inference_delay": 0,
            "inference_delay": 0,
        }

    @torch.inference_mode()
    def infer(
        self,
        obs,
        inference_delay=0,
        execution_horizon=ACTION_SHAPE[0],
        clear_prefix=False,
        noise_plot=False,
    ):
        """Return a fresh action chunk for each request in synchronous mode."""
        if "_rserl_event" in obs:
            return {"ok": True, "event": str(obs["_rserl_event"])}
        if "_rserl_gate_query" in obs:
            return {"ok": True, "ready": True}

        state = np.asarray(obs.get("state"), dtype=np.float32).reshape(-1)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError(f"Expected {STATE_DIM} finite state values")

        images = obs.get("images")
        if not isinstance(images, dict) or images.keys() != CAMERA_MAP.keys():
            raise ValueError(f"Expected camera keys {list(CAMERA_MAP)}")

        prompt = obs.get("prompt", self.default_prompt)
        if not isinstance(prompt, str):
            raise ValueError("Expected prompt to be a string")

        batch = {"observation.state": torch.tensor(state), "task": prompt}
        for source, target in CAMERA_MAP.items():
            image = np.asarray(images[source])
            if image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
                raise ValueError(f"Expected {source} to be a uint8 RGB image of shape {IMAGE_SHAPE}")
            batch[target] = torch.tensor(image, dtype=torch.float32).div_(255)

        normalized = self.policy.predict_action_chunk(self.preprocessor(batch))
        actions = self.postprocessor(normalized).squeeze(0).float().cpu().numpy()
        if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite actions of shape {ACTION_SHAPE}, got {actions.shape}")
        return {"actions": actions}


class Cr1PolicyServer(WebsocketPolicyServer):
    async def run(self):
        async with serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            ping_interval=None,
        ) as server:
            print(
                f"[CR1 READY] Listening on {self._host}:{self._port}. "
                "Waiting for Orin inference requests.",
                flush=True,
            )
            await server.serve_forever()


class InterventionPolicyServer(Cr1PolicyServer):
    """Request-driven inference with explicit control for each connection."""

    async def _handler(self, websocket):
        packer = msgpack_numpy.Packer()
        paused = True
        generation = 0
        await websocket.send(packer.pack({**self._metadata, "cr1_session_control": 1}))
        try:
            async for frame in websocket:
                request = msgpack_numpy.unpackb(frame)
                command = request.pop("cr1_session_control", None)
                if command in ("pause", "resume"):
                    paused = command == "pause"
                    generation += 1
                    logging.info("CR1 session %s generation=%d", command, generation)
                    response = {"cr1_session_ack": command, "generation": generation}
                elif command is not None or paused:
                    response = {"cr1_session_error": "invalid command or paused session"}
                else:
                    response = self._policy.infer(
                        request,
                        request.pop("inference_delay", 0),
                        request.pop("execution_horizon", 25),
                        clear_prefix=bool(request.pop("clear_prefix", False)),
                        noise_plot=bool(request.pop("noise_plot", False)),
                    )
                await websocket.send(packer.pack(response))
        except ConnectionClosed:
            pass
        except Exception:
            logging.exception("CR1 inference session failed")
            await websocket.close(code=1011, reason="CR1 inference session failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="LeRobot pretrained_model directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--default-prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--intervention-session", action="store_true")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (checkpoint / name).is_file():
            parser.error(f"Missing checkpoint file: {checkpoint / name}")

    config = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(config, PI05Config):
        parser.error("Expected a LeRobot PI0.5 checkpoint")
    if not all(key in config.input_features for key in CAMERA_MAP.values()):
        parser.error("Checkpoint does not provide all three CR1 camera inputs")
    action = config.output_features.get("action")
    if action is None or (config.chunk_size, *action.shape) != ACTION_SHAPE:
        parser.error(f"Checkpoint must produce actions of shape {ACTION_SHAPE}")
    if config.rtc_config is not None and config.rtc_config.enabled:
        parser.error("The CR1 LeRobot server supports synchronous checkpoints")

    config.device = args.device
    config.gradient_checkpointing = False
    policy = PI05Policy(config)
    load_model(policy, str(checkpoint / "model.safetensors"), strict=True)
    policy.eval()
    preprocessor_overrides = {
        "device_processor": {"device": args.device},
        "pi05_prepare_state_tokenizer_processor_step": {
            "max_state_dim": config.max_state_dim,
        },
    }
    local_tokenizer = checkpoint.parent / "tokenizer"
    if local_tokenizer.is_dir():
        logging.info("Loading local CR1 tokenizer from %s", local_tokenizer)
        preprocessor_overrides["tokenizer_processor"] = {
            "tokenizer_name": str(local_tokenizer),
        }
    preprocessor, postprocessor = make_pre_post_processors(
        config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides=preprocessor_overrides,
    )
    adapter = Cr1LeRobotPolicy(policy, preprocessor, postprocessor, args.default_prompt)
    logging.info("Serving CR1 PI0.5 on %s:%d from %s", args.host, args.port, checkpoint)
    server_type = InterventionPolicyServer if args.intervention_session else Cr1PolicyServer
    server_type(
        policy=adapter, host=args.host, port=args.port, metadata=adapter.metadata
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
