//! Non-blocking background bridge between the Rust World loop and the Python Neural Core.

use crate::block::BlockStateId;
use crate::coords::{BlockPos, ChunkPos};
use crate::world::World;
use neurocraft_protocol::{
    AiToClientMsg, ClientToAiMsg, WorldManifest, decode_chunk_rle, read_frame, write_frame,
};
use std::io::{BufReader, BufWriter};
use std::net::TcpStream;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

pub struct AiBridge {
    tx: Sender<ClientToAiMsg>,
    rx: Receiver<AiToClientMsg>,
}

impl AiBridge {
    pub fn connect(addr: &str) -> std::io::Result<Self> {
        let stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        let read_stream = stream.try_clone()?;

        let (out_tx, out_rx) = mpsc::channel::<ClientToAiMsg>();
        let (in_tx, in_rx) = mpsc::channel::<AiToClientMsg>();

        thread::Builder::new()
            .name("ai-bridge-tx".into())
            .spawn(move || {
                let mut writer = BufWriter::new(stream);
                while let Ok(msg) = out_rx.recv() {
                    if let Err(e) = write_frame(&mut writer, &msg) {
                        log::warn!("AI bridge write closed: {}", e);
                        break;
                    }
                }
            })?;

        thread::Builder::new()
            .name("ai-bridge-rx".into())
            .spawn(move || {
                let mut reader = BufReader::new(read_stream);
                loop {
                    match read_frame::<_, AiToClientMsg>(&mut reader) {
                        Ok(msg) => {
                            if in_tx.send(msg).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            log::info!("AI bridge read stream ended: {}", e);
                            break;
                        }
                    }
                }
            })?;

        Ok(Self {
            tx: out_tx,
            rx: in_rx,
        })
    }

    pub fn send(&self, msg: ClientToAiMsg) -> bool {
        self.tx.send(msg).is_ok()
    }

    pub fn poll_and_apply(&self, world: &mut World, max_messages: usize) -> usize {
        let mut applied = 0;
        while applied < max_messages {
            let Ok(msg) = self.rx.try_recv() else {
                break;
            };
            apply_ai_message(world, msg);
            applied += 1;
        }
        applied
    }
}

pub fn apply_manifest_to_world(world: &mut World, manifest: WorldManifest) {
    world.graphics = manifest.graphics;
    world.environment = manifest.environment;
    for tex in &manifest.custom_textures {
        if let Err(e) = world.textures.apply_upload(tex) {
            log::warn!("Texture upload warning: {}", e);
        }
    }
    for cm in manifest.custom_meshes {
        world.custom_meshes.insert(cm.mesh_id, cm);
    }
    for def in manifest.custom_blocks {
        world.registry.register_or_update(def);
    }
    world
        .director_log
        .push(("WORLD".into(), manifest.story_hook));
    world.mark_all_chunks_dirty();
}

pub fn apply_ai_message(world: &mut World, msg: AiToClientMsg) {
    match msg {
        AiToClientMsg::WorldInitialized { manifest } => {
            apply_manifest_to_world(world, manifest);
        }
        AiToClientMsg::SetGraphicsProfile {
            profile,
            remesh_world,
        } => {
            world.graphics = profile;
            if remesh_world {
                world.mark_all_chunks_dirty();
            }
        }
        AiToClientMsg::RegisterBlocks {
            blocks,
            remesh_world,
        } => {
            for def in blocks {
                world.registry.register_or_update(def);
            }
            if remesh_world {
                world.mark_all_chunks_dirty();
            }
        }
        AiToClientMsg::UploadTextures { textures } => {
            for tex in &textures {
                if let Err(e) = world.textures.apply_upload(tex) {
                    log::warn!("Live texture upload error: {}", e);
                }
            }
        }
        AiToClientMsg::UploadCustomMeshes {
            meshes,
            remesh_world,
        } => {
            for cm in meshes {
                world.custom_meshes.insert(cm.mesh_id, cm);
            }
            if remesh_world {
                world.mark_all_chunks_dirty();
            }
        }
        AiToClientMsg::ChunkData {
            chunk_pos,
            rle_voxels,
        } => match decode_chunk_rle(&rle_voxels) {
            Ok(dense) => {
                world.insert_chunk_tensor(ChunkPos::from_array(chunk_pos), &dense);
            }
            Err(e) => log::error!("Failed to decode AI chunk {:?}: {}", chunk_pos, e),
        },
        AiToClientMsg::VoxelPatch { reason, edits } => {
            for edit in edits {
                world.set_block(BlockPos::from_array(edit.pos), BlockStateId(edit.block_id));
            }
            if !reason.is_empty() {
                world.director_log.push(("AI-PATCH".into(), reason));
            }
        }
        AiToClientMsg::UpdateEnvironment {
            environment,
            narrative,
        } => {
            world.environment = environment;
            if let Some(text) = narrative {
                world.director_log.push(("ATMOSPHERE".into(), text));
            }
        }
        AiToClientMsg::SpawnOrUpdateEntities { entities } => {
            for ent in entities {
                world.entities.insert(ent.entity_id, ent);
            }
        }
        AiToClientMsg::DirectorMessage { speaker, text } => {
            log::info!("[{}] {}", speaker, text);
            world.director_log.push((speaker, text));
        }
    }
}
