function results = myo_lane_follow(domainID)
%MYO_LANE_FOLLOW Drive Myo in the straight Task 1 Gazebo world.
% Start Gazebo with autonomy:=false and run lane_detector_node.py separately.
% Call results = myo_lane_follow() on the default ROS 2 domain (0).

arguments
    domainID (1,1) double {mustBeInteger, mustBeNonnegative} = 0
end

udpProfile = fullfile(matlabroot, "toolbox", "ros", "utilities", ...
    "resources", "fastdds.xml");
assert(isfile(udpProfile), "The ROS Toolbox Fast DDS profile is missing.");
setenv("FASTRTPS_DEFAULT_PROFILES_FILE", udpProfile);

node = ros2node("/matlab_myo_controller", domainID);
nodes = string(ros2("node", "list", "DomainID", domainID));
assert(~any(nodes == "/motion_controller_node", "all"), ...
    "The Python motion controller is running. Relaunch with autonomy:=false.");

laneSub = ros2subscriber(node, "/perception/lane_error", ...
    "geometry_msgs/Vector3Stamped", "Reliability", "besteffort", "Depth", 1);
odomSub = ros2subscriber(node, "/diff_drive_base_controller/odom", ...
    "nav_msgs/Odometry", "Reliability", "besteffort", "Depth", 1);
clockSub = ros2subscriber(node, "/clock", ...
    "rosgraph_msgs/Clock", "Reliability", "besteffort", "Depth", 1);

fprintf("Waiting for Gazebo odometry, clock, and lane data...\n");
initialOdom = receive(odomSub, 10);
startClock = receive(clockSub, 10);
startX = initialOdom.pose.pose.position.x;
startTime = stampSeconds(startClock.clock);

[cmdPub, cmd] = ros2publisher(node, "/diff_drive_base_controller/cmd_vel", ...
    "geometry_msgs/TwistStamped");
cmd.header.frame_id = 'base_link';
stopOnExit = onCleanup(@() stopMyo(cmdPub, cmd, clockSub));

% Task 1 gains and speed limits from Myo's Python controller.
lateralGain = 2.4;
headingGain = 1.6;
maxTurnRate = 1.0;        % rad/s
cruiseSpeed = 0.25;       % m/s
reducedSpeed = 0.12;      % m/s
finishDistance = 9.3;     % forward metres from the starting odometry pose
finishApproach = 8.5;     % allow heading hold when tape leaves the camera view
sensorTimeout = 1.0;      % wall seconds to wait for the next camera message
maxRunTime = 240;         % wall seconds

lastAlignedHeading = NaN;
lastAlignedTime = -Inf;
finishingOnHeading = false;
samples = zeros(0, 8);
wallTimer = tic;
nextReport = 0;
stopReason = "Run time limit reached.";

while toc(wallTimer) < maxRunTime
    [lane, received] = receive(laneSub, sensorTimeout);
    if ~received
        stopReason = "Lane messages timed out.";
        break
    end

    odom = odomSub.LatestMessage;
    clock = clockSub.LatestMessage;
    if isempty(odom) || isempty(clock)
        stopReason = "Waiting for fresh odometry and simulation time.";
        break
    end

    simTime = stampSeconds(clock.clock);
    if simTime < startTime || simTime - stampSeconds(lane.header.stamp) > 0.6 ...
            || simTime - stampSeconds(odom.header.stamp) > 0.6
        stopReason = "Simulation reset or sensor data became stale.";
        break
    end

    position = odom.pose.pose.position;
    distance = position.x - startX;
    if distance >= finishDistance
        stopReason = sprintf("Reached Task 1 stop distance at %.2f m.", distance);
        break
    end

    err = lane.vector;
    yaw = odomYaw(odom.pose.pose.orientation);
    if err.z >= 2 && all(isfinite([err.x, err.y]))
        finishingOnHeading = false;
        if abs(err.x) <= 0.05 && abs(err.y) <= 0.10
            lastAlignedHeading = yaw + err.y;
            lastAlignedTime = simTime;
        end
        turnRate = lateralGain * err.x + headingGain * err.y;
        slowdown = min(1.0, abs(err.x) / 0.15);
        speed = cruiseSpeed - 0.5 * (cruiseSpeed - reducedSpeed) * slowdown;
    elseif distance >= finishApproach && ...
            (finishingOnHeading || simTime - lastAlignedTime <= 0.25)
        % The Task 1 road is straight. Hold the last trusted lane heading.
        finishingOnHeading = true;
        headingOffset = lastAlignedHeading - yaw;
        turnRate = headingGain * atan2(sin(headingOffset), cos(headingOffset));
        speed = reducedSpeed;
    else
        speed = 0;
        turnRate = 0;
    end

    turnRate = max(-maxTurnRate, min(maxTurnRate, turnRate));
    cmd.header.stamp = clock.clock;
    cmd.twist.linear.x = speed;
    cmd.twist.angular.z = turnRate;
    send(cmdPub, cmd);

    lateralError = err.x;
    headingError = err.y;
    if err.z < 2
        lateralError = NaN;
        headingError = NaN;
    end
    samples(end+1, :) = [simTime-startTime, distance, position.y, ...
        lateralError, headingError, err.z, speed, turnRate]; %#ok<AGROW>

    if simTime >= nextReport
        fprintf("Forward: %5.2f m | Lane error: %+7.3f m | Lines: %.0f | Turn: %+6.3f rad/s\n", ...
            distance, lateralError, err.z, turnRate);
        nextReport = simTime + 2;
    end
end

clear stopOnExit
results = array2table(samples, "VariableNames", ["TimeS", "DistanceM", ...
    "OdomYM", "LateralErrorM", "HeadingErrorRad", "VisibleLines", ...
    "SpeedMps", "TurnRateRadps"]);
fprintf("%s Zero velocity command sent.\n", stopReason);
end

function seconds = stampSeconds(stamp)
seconds = double(stamp.sec) + 1e-9 * double(stamp.nanosec);
end

function yaw = odomYaw(q)
yaw = atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y^2 + q.z^2));
end

function stopMyo(publisher, command, clockSubscriber)
command.twist.linear.x = 0;
command.twist.angular.z = 0;
for attempt = 1:3
    latestClock = clockSubscriber.LatestMessage;
    if ~isempty(latestClock)
        command.header.stamp = latestClock.clock;
    end
    send(publisher, command);
    pause(0.05);
end
end
