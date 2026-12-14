//! Deterministic 20 TPS (50ms) simulation accumulator decoupled from variable render FPS.

use std::time::Duration;

pub const TICKS_PER_SECOND: u32 = 20;
pub const TICK_DT_SECS: f32 = 1.0 / (TICKS_PER_SECOND as f32);

pub struct TickLoop {
    pub tick_count: u64,
    accumulator: f32,
    max_catchup_ticks: u32,
}

impl Default for TickLoop {
    fn default() -> Self {
        Self::new()
    }
}

impl TickLoop {
    pub const fn new() -> Self {
        Self {
            tick_count: 0,
            accumulator: 0.0,
            max_catchup_ticks: 5,
        }
    }

    /// Feed elapsed frame wall-time and return `(ticks_to_run_now, partial_tick_alpha)`.
    pub fn advance(&mut self, elapsed: Duration) -> (u32, f32) {
        let frame_secs = elapsed.as_secs_f32().min(0.25);
        self.accumulator += frame_secs;

        let mut steps = 0;
        while self.accumulator >= TICK_DT_SECS && steps < self.max_catchup_ticks {
            self.accumulator -= TICK_DT_SECS;
            self.tick_count += 1;
            steps += 1;
        }
        if self.accumulator >= TICK_DT_SECS {
            self.accumulator = 0.0;
        }
        let partial_tick = (self.accumulator / TICK_DT_SECS).clamp(0.0, 1.0);
        (steps, partial_tick)
    }
}
