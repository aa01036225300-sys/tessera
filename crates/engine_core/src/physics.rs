//! Swept AABB Voxel Collision & Entity Physics (`f64` world precision).
//!
//! Mirrors Minecraft's axis-separated AABB collision resolution (`Entity.collide`),
//! enhanced with 64-bit precision (no jitter far from origin), smooth curb/stair auto-step,
//! and flight mode toggle for inspecting tall AI-generated structures.

use crate::coords::BlockPos;
use crate::world::World;
use glam::{DVec3, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    pub fn from_feet_and_size(feet: DVec3, width: f64, height: f64) -> Self {
        let hw = width * 0.5;
        Self {
            min: DVec3::new(feet.x - hw, feet.y, feet.z - hw),
            max: DVec3::new(feet.x + hw, feet.y + height, feet.z + hw),
        }
    }

    #[inline]
    pub fn translated(self, delta: DVec3) -> Self {
        Self {
            min: self.min + delta,
            max: self.max + delta,
        }
    }

    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }
}

#[derive(Debug, Clone)]
pub struct PhysicsBody {
    /// Feet position in 64-bit world space.
    pub position: DVec3,
    /// Previous tick position for smooth render-frame interpolation (`lerp(prev, pos, partial_tick)`).
    pub prev_position: DVec3,
    pub velocity: Vec3,
    pub width: f64,
    pub height: f64,
    pub eye_height: f64,
    pub on_ground: bool,
    pub flying: bool,
    pub step_height: f64,
}

impl PhysicsBody {
    /// Standard human player proportions (`0.6m` wide, `1.8m` tall, `1.62m` eye level — just like Minecraft).
    pub fn new_player(spawn: DVec3) -> Self {
        Self {
            position: spawn,
            prev_position: spawn,
            velocity: Vec3::ZERO,
            width: 0.6,
            height: 1.8,
            eye_height: 1.62,
            on_ground: false,
            flying: false,
            step_height: 0.55,
        }
    }

    #[inline]
    pub fn aabb(&self) -> Aabb {
        Aabb::from_feet_and_size(self.position, self.width, self.height)
    }

    #[inline]
    pub fn interpolated_eye_pos(&self, partial_tick: f32) -> DVec3 {
        let t = (partial_tick as f64).clamp(0.0, 1.0);
        let p = self.prev_position.lerp(self.position, t);
        DVec3::new(p.x, p.y + self.eye_height, p.z)
    }

    /// Advance one fixed simulation step (`dt` = `0.05s` at 20 TPS).
    pub fn step(&mut self, world: &World, wish_vel: Vec3, jump: bool, dt: f32) {
        self.prev_position = self.position;

        if self.flying {
            self.velocity = wish_vel;
            let delta = DVec3::new(
                (self.velocity.x * dt) as f64,
                (self.velocity.y * dt) as f64,
                (self.velocity.z * dt) as f64,
            );
            self.move_and_slide(world, delta);
            return;
        }

        // Horizontal control + gravity
        let accel = if self.on_ground { 14.0 } else { 4.5 };
        let blend = (accel * dt).min(1.0);
        self.velocity.x += (wish_vel.x - self.velocity.x) * blend;
        self.velocity.z += (wish_vel.z - self.velocity.z) * blend;

        if jump && self.on_ground {
            self.velocity.y = 9.2; // clears > 1.25m blocks cleanly
            self.on_ground = false;
        }

        self.velocity.y -= world.environment.gravity * dt;
        self.velocity.y = self.velocity.y.max(-78.0); // terminal velocity

        let delta = DVec3::new(
            (self.velocity.x * dt) as f64,
            (self.velocity.y * dt) as f64,
            (self.velocity.z * dt) as f64,
        );
        self.move_and_slide(world, delta);
    }

    /// Axis-by-axis swept voxel AABB collision resolution with curb step-up.
    pub fn move_and_slide(&mut self, world: &World, delta: DVec3) {
        let mut box_now = self.aabb();
        let broad = Aabb {
            min: DVec3::new(
                box_now.min.x + delta.x.min(0.0) - 0.1,
                box_now.min.y + delta.y.min(0.0) - 0.1,
                box_now.min.z + delta.z.min(0.0) - 0.1,
            ),
            max: DVec3::new(
                box_now.max.x + delta.x.max(0.0) + 0.1,
                box_now.max.y + delta.y.max(0.0) + self.step_height + 0.1,
                box_now.max.z + delta.z.max(0.0) + 0.1,
            ),
        };
        let colliders = collect_solid_block_aabbs(world, broad);

        // 1. Resolve Y first (Minecraft order: Y -> X -> Z)
        let dy = clip_axis_y(&colliders, box_now, delta.y);
        box_now = box_now.translated(DVec3::new(0.0, dy, 0.0));
        let hit_y = (dy - delta.y).abs() > 1e-7;
        self.on_ground = hit_y && delta.y < 0.0;
        if hit_y {
            self.velocity.y = 0.0;
        }

        // 2. Resolve X & Z
        let dx = clip_axis_x(&colliders, box_now, delta.x);
        let box_after_x = box_now.translated(DVec3::new(dx, 0.0, 0.0));
        let dz = clip_axis_z(&colliders, box_after_x, delta.z);
        let mut final_box = box_after_x.translated(DVec3::new(0.0, 0.0, dz));

        let blocked_horiz = (dx - delta.x).abs() > 1e-7 || (dz - delta.z).abs() > 1e-7;

        // Optional auto-step over 0.5m curbs / slabs when walking on ground
        if self.on_ground && blocked_horiz && self.step_height > 0.0 {
            let up = clip_axis_y(&colliders, box_now, self.step_height);
            if up > 1e-4 {
                let raised = box_now.translated(DVec3::new(0.0, up, 0.0));
                let sdx = clip_axis_x(&colliders, raised, delta.x);
                let raised_x = raised.translated(DVec3::new(sdx, 0.0, 0.0));
                let sdz = clip_axis_z(&colliders, raised_x, delta.z);
                let raised_xz = raised_x.translated(DVec3::new(0.0, 0.0, sdz));
                let down = clip_axis_y(&colliders, raised_xz, -up);
                let stepped = raised_xz.translated(DVec3::new(0.0, down, 0.0));

                if sdx * sdx + sdz * sdz > dx * dx + dz * dz {
                    final_box = stepped;
                }
            }
        }

        if ((final_box.min.x - box_now.min.x) - delta.x).abs() > 1e-7 {
            self.velocity.x = 0.0;
        }
        if ((final_box.min.z - box_now.min.z) - delta.z).abs() > 1e-7 {
            self.velocity.z = 0.0;
        }

        self.position = DVec3::new(
            (final_box.min.x + final_box.max.x) * 0.5,
            final_box.min.y,
            (final_box.min.z + final_box.max.z) * 0.5,
        );
    }
}

fn collect_solid_block_aabbs(world: &World, region: Aabb) -> Vec<Aabb> {
    let min_x = region.min.x.floor() as i64;
    let max_x = region.max.x.floor() as i64;
    let min_y = region.min.y.floor() as i64;
    let max_y = region.max.y.floor() as i64;
    let min_z = region.min.z.floor() as i64;
    let max_z = region.max.z.floor() as i64;

    let mut out = Vec::new();
    for y in min_y..=max_y {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                let id = world.get_block(BlockPos::new(x, y, z));
                if world.registry.is_solid(id) {
                    out.push(Aabb {
                        min: DVec3::new(x as f64, y as f64, z as f64),
                        max: DVec3::new((x + 1) as f64, (y + 1) as f64, (z + 1) as f64),
                    });
                }
            }
        }
    }
    out
}

const EPS: f64 = 1e-7;

fn clip_axis_y(colliders: &[Aabb], mover: Aabb, mut dy: f64) -> f64 {
    for c in colliders {
        if mover.max.x > c.min.x + EPS
            && mover.min.x < c.max.x - EPS
            && mover.max.z > c.min.z + EPS
            && mover.min.z < c.max.z - EPS
        {
            if dy > 0.0 && mover.max.y <= c.min.y + EPS {
                dy = dy.min(c.min.y - mover.max.y);
            } else if dy < 0.0 && mover.min.y >= c.max.y - EPS {
                dy = dy.max(c.max.y - mover.min.y);
            }
        }
    }
    dy
}

fn clip_axis_x(colliders: &[Aabb], mover: Aabb, mut dx: f64) -> f64 {
    for c in colliders {
        if mover.max.y > c.min.y + EPS
            && mover.min.y < c.max.y - EPS
            && mover.max.z > c.min.z + EPS
            && mover.min.z < c.max.z - EPS
        {
            if dx > 0.0 && mover.max.x <= c.min.x + EPS {
                dx = dx.min(c.min.x - mover.max.x);
            } else if dx < 0.0 && mover.min.x >= c.max.x - EPS {
                dx = dx.max(c.max.x - mover.min.x);
            }
        }
    }
    dx
}

fn clip_axis_z(colliders: &[Aabb], mover: Aabb, mut dz: f64) -> f64 {
    for c in colliders {
        if mover.max.y > c.min.y + EPS
            && mover.min.y < c.max.y - EPS
            && mover.max.x > c.min.x + EPS
            && mover.min.x < c.max.x - EPS
        {
            if dz > 0.0 && mover.max.z <= c.min.z + EPS {
                dz = dz.min(c.min.z - mover.max.z);
            } else if dz < 0.0 && mover.min.z >= c.max.z - EPS {
                dz = dz.max(c.max.z - mover.min.z);
            }
        }
    }
    dz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::BlockStateId;

    #[test]
    fn player_lands_on_floor_without_tunneling() {
        let mut world = World::new();
        for x in -2..=2 {
            for z in -2..=2 {
                world.set_block(BlockPos::new(x, 10, z), BlockStateId(1));
            }
        }
        let mut player = PhysicsBody::new_player(DVec3::new(0.5, 13.0, 0.5));
        for _ in 0..40 {
            player.step(&world, Vec3::ZERO, false, 0.05);
        }
        assert!(player.on_ground);
        assert!((player.position.y - 11.0).abs() < 1e-4);
    }
}
