//! 3D First-Person Camera with 64-bit world position support and right-handed perspective matrix.

use glam::{DVec3, Mat4, Vec3};

#[derive(Debug, Clone)]
pub struct Camera {
    pub eye: DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_radians: f32,
    pub z_near: f32,
    pub z_far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: DVec3::new(-8.0, 22.0, -24.0),
            yaw: 0.62,
            pitch: -0.12,
            fov_y_radians: 72.0_f32.to_radians(),
            z_near: 0.1,
            z_far: 1200.0,
        }
    }
}

impl Camera {
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cy * cp, sp, sy * cp).normalize_or_zero()
    }

    pub fn forward_flat(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cy, 0.0, sy).normalize_or_zero()
    }

    pub fn right_flat(&self) -> Vec3 {
        let f = self.forward_flat();
        f.cross(Vec3::Y).normalize_or_zero()
    }

    pub fn rotate_mouse(&mut self, dx: f32, dy: f32, sensitivity: f32) {
        self.yaw += dx * sensitivity;
        self.pitch = (self.pitch - dy * sensitivity).clamp(-1.54, 1.54);
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye_f32 = Vec3::new(self.eye.x as f32, self.eye.y as f32, self.eye.z as f32);
        let dir = self.forward();
        let view = Mat4::look_to_rh(eye_f32, dir, Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov_y_radians, aspect.max(0.1), self.z_near, self.z_far);
        proj * view
    }
}
