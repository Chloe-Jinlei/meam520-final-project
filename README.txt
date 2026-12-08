MEAM520 - direct execution through the assignment's allowed commands

Updated final.py and pnp.py in this directory.
Release revision: hardware open/close commands run in the task thread.
Only simulation uses the asynchronous gripper command worker.
Removed application-level grasp-width, grasp-offset, carrying-width,
release-pose/contact, release-width, settling, and placement verification gates.
Removed application-level contact/trajectory-error retreat and retry branches.
Gripper commands wait for the command to return, then use a fixed settling delay.
Hardware release calls open_gripper() directly in the task thread.
After the call returns, wait up to 2 seconds for width >= 0.040 m sustained
for 0.15 seconds. If opening is not confirmed, send one more open command.
The 0.040 m threshold matches this robot's observed 0.0450-0.0451 m reading
after the user confirmed successful release; the former 0.070 m threshold
incorrectly rejected that open state. The closed 0.0358 m case still fails.
If both attempts fail, ReleaseError leaves the arm at placement: no retreat,
no return to the source table, no next pickup, and no placement count increment.
This release confirmation is the only restored task validation gate.
The original grasp-width rejection (including 0.0003 m) remains removed.
Simulation uses one direct open call followed by 5 seconds at the placement pose.
The arm then executes the placement retreat before starting the next pickup.
RELEASE log lines show each call and measured width before/after it.
The course wrapper discards the underlying success result. Confirmation uses
measured finger positions, not the wrapper return. An open gripper does not
verify the final position of the placed cube.
Measured gripper width is logged; it is not used to accept or reject a grasp.
None or False return values do not trigger a custom stop/reopen/retry.
Exceptions raised by the course interface still propagate normally.

Actuator commands remain restricted to:
safe_move_to_position, safe_move_to_touch,
safe_set_joint_positions_velocities, open_gripper, close_gripper.
Course interface protections are unchanged. IK, path planning, target detection,
match timing and ROS shutdown handling remain part of normal execution.
Placement counts now count completed command sequences, not verified placements.

Copy final.py and pnp.py together into your existing labs/final directory.
Keep kin.py and warm.py alongside them. hw_check.py is an optional separate
diagnostic program and is not imported or run by final.py.

From the course repository: MOVE=position python3 labs/final/final.py
Validated offline only; this revision has not been run on the physical robot.
Removing a stop condition does not resolve the unexplained 0.0003 m reading.
