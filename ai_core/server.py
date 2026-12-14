#!/usr/bin/env python3
"""
NeuroCraft Live Python Neural Server.

Streams full visual & geometric identity updates (`GraphicsProfile`, `64x64` `TextureLayerUpload`s,
`CustomMeshUpload` 3D geometries, `32x32x32` RLE chunks, and progressive live world detailing)
to the Rust `wgpu` engine in real time.
"""

from __future__ import annotations

import argparse
import json
import socket
import socketserver
import struct
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_core.models.voxel_vqvae3d import TORCH_AVAILABLE
from ai_core.world_synth import ActiveWorldSession, WorldSynthesizer, encode_chunk_rle

MAX_FRAME_BYTES = 64 * 1024 * 1024


def read_frame(sock: socket.socket) -> Optional[Dict[str, Any]]:
    header = _recv_exact(sock, 4)
    if not header:
        return None
    (length,) = struct.unpack(">I", header)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"Frame size {length} exceeds MAX_FRAME_BYTES")
    payload = _recv_exact(sock, length)
    if not payload:
        return None
    return json.loads(payload.decode("utf-8"))


def write_frame(sock: socket.socket, msg: Dict[str, Any]) -> None:
    raw = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    header = struct.pack(">I", len(raw))
    sock.sendall(header + raw)


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class SharedNeuralState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.synth = WorldSynthesizer()
        self.sessions: Dict[str, ActiveWorldSession] = {}
        self.latest_world: Optional[str] = None


SHARED = SharedNeuralState()


class NeuralTcpHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        active_world_name: Optional[str] = None

        while True:
            try:
                msg = read_frame(self.request)
            except (ConnectionResetError, BrokenPipeError):
                break
            if msg is None:
                break

            kind = msg.get("msg")

            if kind == "init_world":
                world_name = msg.get("world_name", "default_world")
                prompt = msg.get("prompt", "обычный ванильный майнкрафт")
                seed = int(msg.get("seed", 2026))

                with SHARED.lock:
                    session, manifest = SHARED.synth.init_world(world_name, prompt, seed)
                    SHARED.sessions[world_name] = session
                    SHARED.latest_world = world_name
                    active_world_name = world_name

                print(
                    f"[AI-Core] Initialized world '{world_name}' | Mode: {session.graphics['mode']} | "
                    f"Textures: {len(session.custom_textures)} | 3D Meshes: {len(session.custom_meshes)}",
                    flush=True,
                )
                write_frame(self.request, {"msg": "world_initialized", "manifest": manifest})
                if session.entities:
                    write_frame(
                        self.request,
                        {"msg": "spawn_or_update_entities", "entities": session.entities},
                    )

            elif kind == "request_chunks":
                coords = msg.get("chunks", [])
                newly_attached = False
                with SHARED.lock:
                    session = self._resolve_session(active_world_name)
                    if active_world_name is None and session is not None:
                        active_world_name = session.world_name
                        newly_attached = True

                if session is None:
                    session, _ = SHARED.synth.init_world(
                        "vanilla_world", "обычный ванильный майнкрафт", 2026
                    )
                    with SHARED.lock:
                        SHARED.sessions[session.world_name] = session
                        SHARED.latest_world = session.world_name
                        active_world_name = session.world_name
                    newly_attached = True

                if newly_attached:
                    if session.custom_textures:
                        write_frame(
                            self.request,
                            {"msg": "upload_textures", "textures": session.custom_textures},
                        )
                    if session.custom_meshes:
                        write_frame(
                            self.request,
                            {
                                "msg": "upload_custom_meshes",
                                "meshes": session.custom_meshes,
                                "remesh_world": False,
                            },
                        )
                    if session.custom_blocks:
                        write_frame(
                            self.request,
                            {
                                "msg": "register_blocks",
                                "blocks": session.custom_blocks,
                                "remesh_world": False,
                            },
                        )
                    write_frame(
                        self.request,
                        {
                            "msg": "set_graphics_profile",
                            "profile": session.graphics,
                            "remesh_world": False,
                        },
                    )
                    if session.entities:
                        write_frame(
                            self.request,
                            {"msg": "spawn_or_update_entities", "entities": session.entities},
                        )

                for cxyz in coords:
                    cx, cy, cz = int(cxyz[0]), int(cxyz[1]), int(cxyz[2])
                    voxels = SHARED.synth.generate_chunk(session, cx, cy, cz)
                    rle = encode_chunk_rle(voxels)
                    write_frame(
                        self.request,
                        {
                            "msg": "chunk_data",
                            "chunk_pos": [cx, cy, cz],
                            "rle_voxels": rle,
                        },
                    )

            elif kind == "player_tick":
                with SHARED.lock:
                    session = self._resolve_session(active_world_name)
                    if session is None:
                        continue
                    directives = SHARED.synth.process_player_tick(
                        session=session,
                        tick=int(msg.get("tick", 0)),
                        position=msg.get("position", [0.0, 0.0, 0.0]),
                        velocity=msg.get("velocity", [0.0, 0.0, 0.0]),
                        look_dir=msg.get("look_dir", [1.0, 0.0, 0.0]),
                        events=msg.get("events", []),
                    )
                for out_msg in directives:
                    write_frame(self.request, out_msg)

    @staticmethod
    def _resolve_session(name: Optional[str]) -> Optional[ActiveWorldSession]:
        if name and name in SHARED.sessions:
            return SHARED.sessions[name]
        if SHARED.latest_world and SHARED.latest_world in SHARED.sessions:
            return SHARED.sessions[SHARED.latest_world]
        return None


class ThreadedTcpServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroCraft Python Neural Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7878)
    args = parser.parse_args()

    backend_note = (
        "PyTorch available"
        if TORCH_AVAILABLE
        else "Adaptive Morphing Synth active (install torch for training)"
    )
    with ThreadedTcpServer((args.host, args.port), NeuralTcpHandler) as srv:
        print(f"[AI-Core] Listening on {args.host}:{args.port} ({backend_note})", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\n[AI-Core] Shutting down.")


if __name__ == "__main__":
    main()
