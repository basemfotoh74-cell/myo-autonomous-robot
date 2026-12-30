#include "../esp32/imu_lane/lane_core.h"
extern "C" {
LaneCore *core_new() { return new LaneCore(); }
void core_free(LaneCore *c) { delete c; }
int core_receive(LaneCore *c, const char *s, uint32_t now) { return c->receive(s, now); }
void core_range(LaneCore *c, float m) { c->range(m); }
int core_wants_calibration(LaneCore *c) { return c->calibrationRequested; }
void core_calibrated(LaneCore *c, int ok) { c->calibrated(ok); }
void core_step(LaneCore *c, uint32_t now, float dt, float dl, float dr, double yaw, float rate, int *o) {
  c->step(now, dt, dl, dr, yaw, rate); o[0] = c->left; o[1] = c->right; o[2] = c->state; }
const char *core_event(LaneCore *c) { const char *e = c->event; c->event = nullptr; return e; }
int core_telemetry(LaneCore *c, char *b, int n, uint32_t now) { return c->telemetry(b, n, now); }
}
