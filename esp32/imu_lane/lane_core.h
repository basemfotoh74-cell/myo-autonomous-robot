// Lane-line follower: no hardware access here, so the same code is tested on a PC.
// Angles are radians, distances metres. +y and +yaw are LEFT.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct LaneCore {
  enum State { IDLE, CALIBRATING, READY, RUNNING, DONE, FAULT };

  // Tuning. Heading and rate gains are the ones from the proven IMU sketch.
  static constexpr int kBasePwm = 255, kTask2Pwm = 175, kMaxPwm = 255, kFinalPwm = 130, kTrim = 10;
  static constexpr float kHeadingKp = 3.5f, kRateKp = 3.2f, kRateKi = 4.0f, kMaxRate = 30.0f;
  // Calm on the straight (the real robot turns late, so stronger gains make it zigzag), firm in a lane change.
  static constexpr float kStraightLateral = 1.0f, kStraightHeading = 3.0f;
  // Right after entering the left lane: move to its middle at once.
  // Not when returning right: there it swings the robot towards the second box.
  static constexpr float kSettleLateral = 1.5f, kSettleApproach = 0.22f, kSettleLength = 1.5f;  // rad per m, rad, m
  static constexpr float kSettleHeading = 3.5f;
  static constexpr float kLateral = 2.0f, kMaxApproach = 0.22f;  // rad per m, rad
  static constexpr float kSlowDistance = 0.6f;
  static constexpr uint32_t kStallMs = 4000;
  // Task 2 lane change: straight diagonal of about 30 degrees with a smooth start and end.
  static constexpr float kChangeLength = 1.1f, kChangeRamp = 0.35f, kChangeRate = 60.0f;  // m, m, deg/s
  // The real robot turns slowly and late, so a lane change drives slower, looks ahead on its
  // path, and may turn the inner wheel backwards.
  static constexpr float kTurnPwm = 130, kTurnReverse = 170, kPreview = 0.35f;  // duty, duty, s
  static constexpr float kProof = 0.20f;        // m driven while the obstacle stayed at one place
  static constexpr float kRearm = 0.5f;         // m driven in the new lane before looking for the next obstacle
  static constexpr float kTooClose = 0.68f;     // m: no room left to go around, so stop
  // Pointing slightly left, the sensor also hears the edge of the left wall from up to 2.3 m.
  // So from the left lane, farther than kSure only counts while driving straight.
  static constexpr float kSure = 1.5f, kStraight = 0.025f;  // m, rad
  // The two boxes stand 4 m apart. Anything sooner is probably the wall, so it must be really near.
  static constexpr float kApart = 3.0f, kNear = 1.0f;  // m
  static constexpr float kTouching = 0.12f;     // m: stop even in the middle of a lane change

  State state = IDLE;
  bool calibrationRequested = false;
  const char *event = nullptr;
  double x = 0, y = 0, previousYaw = 0, yaw = 0;
  float rate = 0, speed = 0, integral = 0, boost = 0;
  double lineC = 0, lineTheta = 0, goal = 10.0;
  bool haveLine = false;
  uint32_t lineMs = 0, startedMs = 0, movingMs = 0;
  int left = 0, right = 0;
  // Task 2. The line from the Pi is always the RIGHT lane centre; the left lane is laneWidth beside it.
  bool twoLanes = false, changing = false;
  float laneWidth = 0.435f, trigger = 1.0f, distanceAhead = -2.0f;  // -1 nothing seen, -2 sensor silent
  int lane = 0, changes = 0, closeHits = 0;   // lane: 0 right, 1 left
  double changeStart = 0, changeLength = 1.0, armAt = 0;
  double boxAt = 0, passed = -1e9;  // the box being avoided, and the place up to which boxes are behind us
  int straightHits = 0;
  double settleEnd = -1;  // place where the firm steering after a lane change ends
  static constexpr int kPings = 16;
  double pingAt[kPings] = {};   // where the robot was, along the road
  float pingFar[kPings] = {};   // what it measured there; 4 m when nothing was heard
  int pings = 0;

  static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
  double along() const { return x * cos(lineTheta) + (y - lineC) * sin(lineTheta); }
  double offset() const { return (y - lineC) * cos(lineTheta) - x * sin(lineTheta); }

  void stop(State next, const char *why) { left = right = 0; state = next; event = why; }

  void calibrated(bool ok) {
    calibrationRequested = false;
    x = y = previousYaw = yaw = 0;
    rate = speed = integral = boost = 0;
    haveLine = false;
    twoLanes = changing = false;
    lane = changes = closeHits = pings = 0;
    armAt = boxAt = 0;
    passed = -1e9;
    straightHits = 0;
    settleEnd = -1;
    if (ok) stop(READY, "CALIBRATED"); else stop(FAULT, "IMU_FAILED");
  }

  bool start(uint32_t now) {
    if (state != READY || !haveLine || now - lineMs > 1000) { event = "NOT_READY"; return false; }
    startedMs = movingMs = now;
    integral = boost = 0;
    state = RUNNING;
    event = "RUNNING";
    return true;
  }

  // Where the robot should be beside the right lane centre, and the slope of that path.
  void path(double &side, double &slope, double &bend, double ahead = 0) const {
    side = lane * laneWidth; slope = bend = 0;
    if (!changing) return;
    double s = along() - changeStart + ahead, L = changeLength, r = kChangeRamp;
    s = s < 0 ? 0 : (s > L ? L : s);
    double top = laneWidth / (L - r), direction = lane ? 1 : -1, moved;
    if (s < r) { moved = top * s * s / (2 * r); slope = top * s / r; bend = top / r; }
    else if (s < L - r) { moved = top * (s - r / 2); slope = top; }
    else { double q = L - s; moved = laneWidth - top * q * q / (2 * r); slope = top * q / r; bend = -top / r; }
    side = (lane ? 0 : laneWidth) + direction * moved;
    slope *= direction; bend *= direction;
  }

  // One ultrasonic reading in metres; -1 when there was no echo, -2 when the sensor is silent.
  // The real sensor often reports noise at random distances. Noise can only hide a box behind
  // a SHORTER distance, and it never stays at one place on the road while the robot moves.
  // So an obstacle is real when enough recent readings agree on its place and almost none looked past it.
  void range(float metres) {
    if (metres < -1.5f) { distanceAhead = metres; pings = closeHits = 0; return; }
    double here = along();
    pingAt[pings % kPings] = here;
    pingFar[pings % kPings] = metres > 0 ? metres : 4.0f;
    ++pings;
    distanceAhead = -1;
    bool proven = false;
    int known = pings < kPings ? pings : kPings;
    for (int i = 0; i < known; ++i) {
      double place = pingAt[i] + pingFar[i], sum = 0, first = 1e9, last = -1e9;
      if (pingFar[i] > 3.0f || place < passed) continue;
      float same = 0, past = 0;  // a missing echo is only weak evidence that the road is clear
      for (int k = 0; k < known; ++k) {
        double other = pingAt[k] + pingFar[k];
        if (fabs(other - place) < 0.04) { ++same; sum += other; first = fmin(first, pingAt[k]); last = fmax(last, pingAt[k]); }
        else if (other > place) past += pingFar[k] < 3.99f ? 1.0f : 0.5f;
      }
      float distance = float(sum / (same ? same : 1) - here);
      if (known < 10 || past > 4 || distance < 0.02f) continue;
      // Noise likes some distances (about 0.6 m), so while standing it can look like a box.
      // Only driving proves it: a box gets closer, noise keeps its distance.
      bool moved = same >= 6 && last - first >= kProof;
      if ((moved && !proven) || ((moved || (same >= 7 && !proven)) && (distanceAhead < 0 || distance < distanceAhead))) distanceAhead = distance;
      proven = proven || moved;
    }
    if (!twoLanes || state != RUNNING) return;
    if (yaw - lineTheta > kStraight || !proven) straightHits = 0;
    else if (fabsf(metres - distanceAhead) < 0.06f) ++straightHits;
    else if (straightHits > 0) --straightHits;
    if (changing) {
      closeHits = metres > 0 && metres < kTouching ? closeHits + 1 : 0;
      if (closeHits >= 2) stop(FAULT, "OBSTACLE_TOO_CLOSE");
      return;
    }
    if (!proven || here < armAt || fabs(yaw - lineTheta) > 0.2) return;
    if (distanceAhead < (changes < 2 ? kTooClose : 0.30f)) { stop(FAULT, "OBSTACLE_TOO_CLOSE"); return; }
    float reach = trigger;
    if (lane && straightHits < 4) reach = fminf(reach, kSure);
    if (lane && here + distanceAhead < boxAt + kApart) reach = fminf(reach, kNear);
    if (changes < 2 && distanceAhead <= reach) {
      boxAt = here + distanceAhead;
      lane = 1 - lane;
      ++changes;
      changing = true;
      changeStart = here;
      changeLength = clampf(distanceAhead + 0.1f, 0.85f, kChangeLength);
      event = lane ? "CHANGE_LEFT" : "CHANGE_RIGHT";
    }
  }

  // Message: $BODY*HH where HH is the XOR of BODY. Damaged messages are ignored.
  bool receive(const char *text, uint32_t now) {
    if (text[0] != '$') return false;
    const char *star = strrchr(text, '*');
    if (!star || strlen(star) < 3) return false;
    uint8_t sum = 0;
    for (const char *p = text + 1; p < star; ++p) sum ^= uint8_t(*p);
    if (sum != strtoul(star + 1, nullptr, 16)) return false;
    switch (text[1]) {
      case 'C':
        if (state != RUNNING) { stop(CALIBRATING, "CALIBRATING"); calibrationRequested = true; }
        return true;
      case 'G': return start(now);
      case 'M': {
        float width, far;
        if (state == RUNNING || sscanf(text + 2, ",%f,%f", &width, &far) != 2) return false;
        if (!(width > 0.3f && width < 0.6f && far > 0.6f && far <= 2.0f)) return false;
        laneWidth = width; trigger = far; twoLanes = true;
        event = "TASK2_ON";
        return true;
      }
      case 'S':
        if (state == RUNNING) stop(DONE, "STOPPED"); else left = right = 0;
        return true;
      case 'L': {
        double c, theta, target;
        if (sscanf(text + 2, ",%lf,%lf,%lf", &c, &theta, &target) != 3) return false;
        if (!isfinite(c) || !isfinite(theta) || !isfinite(target) || fabs(theta) > 0.6 || fabs(c) > 2.0) return false;
        lineC = c; lineTheta = theta;
        goal = target < 0.3 ? 0.3 : (target > 12.0 ? 12.0 : target);
        lineMs = now; haveLine = true;
        return true;
      }
    }
    return false;
  }

  // yawNow in radians (continuous), rateNow in degrees/s, dl/dr wheel travel in metres.
  void step(uint32_t now, float dt, float dl, float dr, double yawNow, float rateNow) {
    double distance = (dl + dr) / 2.0, middle = (previousYaw + yawNow) / 2.0;
    x += distance * cos(middle);
    y += distance * sin(middle);
    previousYaw = yaw = yawNow;
    rate += 0.5f * (rateNow - rate);
    speed += 0.06f * (float(distance) / dt - speed);
    if (state != RUNNING) { left = right = 0; return; }

    float remaining = float(goal - along());
    if (remaining <= 0) { stop(DONE, "FINISHED"); return; }

    // Aim gently back at the lane centre line; the IMU loop holds that direction.
    if (changing && along() - changeStart >= changeLength) { changing = false; settleEnd = lane ? along() + kSettleLength : -1; armAt = along() + kRearm; passed = boxAt + 0.4; pings = straightHits = 0; }
    double side, slope, bend;
    path(side, slope, bend);
    double later, slopeLater, bendLater;
    path(later, slopeLater, bendLater, speed * kPreview);
    bool settling = !changing && along() < settleEnd;
    float pull = changing ? kLateral : (settling ? kSettleLateral : kStraightLateral), approach = settling ? kSettleApproach : kMaxApproach;
    float aim = float(lineTheta + atan(slopeLater)) - clampf(pull * float(offset() - side), -approach, approach);
    float error = (aim - float(yaw)) * 57.29578f;
    // Settled: in the middle and straight, after the camera had time to measure the new lane.
    if (settling && along() > settleEnd - kSettleLength + 0.6 && fabs(offset() - side) < 0.025 && fabsf(error) < 3.0f) settleEnd = -1;
    bool turning = twoLanes && (changing || settling || fabsf(error) > 8.0f);
    float limit = turning ? kChangeRate : kMaxRate;
    float wanted = clampf((changing ? kHeadingKp : (settling ? kSettleHeading : kStraightHeading)) * error + float(speed * bendLater / (1 + slopeLater * slopeLater)) * 57.29578f, -limit, limit);
    float rateError = wanted - rate;
    float p = kRateKp * rateError;
    float next = clampf(integral + kRateKi * rateError * dt, -60, 60);
    const int cruise = twoLanes ? kTask2Pwm : kBasePwm;  // Task 2 slower: more ultrasonic readings per metre
    float most = turning ? 300.0f : float(cruise);
    if (fabsf(p + next - kTrim) <= most || (p + next) * rateError < 0) integral = next;
    float steering = clampf(p + integral - kTrim, -most, most);

    float base = cruise - 20.0f * clampf((fabsf(error) - 5.0f) / 15.0f, 0, 1);
    float finish = kFinalPwm + (cruise - kFinalPwm) * clampf(remaining / kSlowDistance, 0, 1);
    if (finish < base) base = finish;
    float ramp = 120.0f + (now - startedMs) / 8.0f;
    if (ramp < base) base = ramp;
    if (turning) base = fminf(base, kTurnPwm);
    else if (fabsf(error) > 25.0f) base = 110;
    // A tired battery gets more duty instead of stopping early.
    bool slow = !turning && now - startedMs > 800 && speed < 0.15f;
    boost = clampf(boost + (slow ? 80.0f : -40.0f) * dt, 0, kMaxPwm - base);
    base += boost;

    if (speed > 0.03f) movingMs = now;
    if (now - movingMs > kStallMs) { stop(FAULT, "WHEELS_NOT_MOVING"); return; }
    float lowest = turning ? -kTurnReverse : 0;
    // At full power no wheel can go faster, so the inner wheel slows down twice as much to steer.
    if (!twoLanes) base = fminf(base, fmaxf(kMaxPwm - fabsf(steering), 110.0f));
    left = int(lroundf(clampf(base - steering, lowest, kMaxPwm)));
    right = int(lroundf(clampf(base + steering, lowest, kMaxPwm)));
  }

  int frame(char *out, size_t size, const char *body) const {
    uint8_t sum = 0;
    for (const char *p = body; *p; ++p) sum ^= uint8_t(*p);
    return snprintf(out, size, "$%s*%02X\n", body, sum);
  }
  int telemetry(char *out, size_t size, uint32_t now) const {
    char body[130];
    snprintf(body, sizeof(body), "T,%lu,%d,%.4f,%.4f,%.5f,%.3f,%d,%d,%.2f,%d,%d", (unsigned long)now, int(state),
             x, y, yaw, double(speed), left, right, double(distanceAhead), lane, int(changing));
    return frame(out, size, body);
  }
};
