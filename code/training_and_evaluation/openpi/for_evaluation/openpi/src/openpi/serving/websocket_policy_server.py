import asyncio
import http
import logging
import time
import traceback

import h5py
import numpy as np

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

logger = logging.getLogger(__name__)


import os

ckpt = os.environ.get("OPENPI_CHECKPOINT", "unknown_ckpt")
# ckpt_tag = Path(ckpt).name  # last path component

ACT_SAVE_DIR = ckpt

os.makedirs(ACT_SAVE_DIR, exist_ok=True)

# Episode bookkeeping (per connection)
EPISODE_COUNTER = 0  # counts connections


def _save_step_array(episode_id: str, array: np.ndarray, name: str) -> None:
    save_path = os.path.join(ACT_SAVE_DIR, f"{episode_id}.h5")
    array = np.asarray(array)

    if array.ndim == 0:
        array = np.expand_dims(array, axis=0)

    count_key = f"{name}_count"

    with h5py.File(save_path, "a") as h5f:
        if name not in h5f:
            h5f.create_dataset(
                name,
                data=array,
                maxshape=(None,) + array.shape[1:],
                chunks=True,
            )
            h5f.create_dataset(count_key, data=np.array(1, dtype=np.int64))
            return

        dataset = h5f[name]
        if dataset.ndim != array.ndim or dataset.shape[1:] != array.shape[1:]:
            raise ValueError(
                f"Shape mismatch for dataset '{name}' in {save_path}: "
                f"existing {dataset.shape}, new {array.shape}."
            )

        old_len = dataset.shape[0]
        new_len = old_len + array.shape[0]
        dataset.resize((new_len,) + dataset.shape[1:])
        dataset[old_len:new_len] = array

        if count_key not in h5f:
            h5f.create_dataset(count_key, data=np.array(1, dtype=np.int64))
        else:
            h5f[count_key][()] = np.array(int(h5f[count_key][()]) + 1, dtype=np.int64)

class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol. See websocket_client_policy.py for a client implementation.

    Currently only implements the `load` and `infer` methods.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        global EPISODE_COUNTER

        EPISODE_COUNTER += 1
        episode_id = EPISODE_COUNTER
        
        
        logger.info(f"Connection from {websocket.remote_address} opened (episode {episode_id})")

        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None


        current_episode_id = None

        while True:
            try:
                start_time = time.monotonic()
                obs = msgpack_numpy.unpackb(await websocket.recv())
                
                episode_id = obs.get("episode_id", "unknown_episode")
                
                
                if episode_id != current_episode_id:
                    current_episode_id = episode_id
                
                
                #_____my modified______
                
                from openpi.models import gemma_fast
                gemma_fast.ACTION_EXPERT_ACTS.clear()
                gemma_fast._layer_counter.clear()
                
                from openpi.models import pi0_fast
                pi0_fast.ACTION_EXPERT_ACTS_fast.clear()
                pi0_fast._layer_counter_fast.clear()

                infer_time = time.monotonic()
                action = self._policy.infer(obs)
                infer_time = time.monotonic() - infer_time


                ###
                acts = gemma_fast.ACTION_EXPERT_ACTS
                post_ffn_list = acts.get("block_post_ffn", [])
                
                #____temp_____
                weight = acts.get("weight", [])
                if weight:
                    np.save(f"{ACT_SAVE_DIR}/weight.npy", np.asarray(weight[0], dtype=np.float32))
                # import pdb
                # pdb.set_trace()
                #____temp_____
                
                acts_fast = pi0_fast.ACTION_EXPERT_ACTS_fast
                logits = acts_fast.get("logits", [])
                
                if post_ffn_list:
                    post_ffn_array = np.stack(
                        [np.asarray(x[0], dtype=np.float32) for x in post_ffn_list],
                        axis=0,
                    )
                    logits_array = np.array([x[0].item() for x in logits])

                    _save_step_array(current_episode_id, post_ffn_array.squeeze()[:-1], "post_ffn")
                    _save_step_array(current_episode_id, logits_array, "tokens")
                    logger.info("Appended feature data for episode %s", current_episode_id)
                ###
                
                
                #_____end my modified_____

                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    # We can only record the last total time since we also want to include the send time.
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise
        logging.info("Connection handler finished.")

def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # Continue with the normal request handling.
    return None

