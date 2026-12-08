### Unitree G1 29-DOF

This directory contains the robot-only Unitree G1 29-DOF MJCF and meshes used
by the humanoid motion-retargeting notebooks. The floating-base model is
composed with a scene-owned floor, lighting, and global MuJoCo options through
`rim_v6.mujoco_sim.merge_mjcfs()`.

- `g1_29dof.xml` — 29 actuated revolute joints plus one floating base
- `meshes/` — visual and collision meshes referenced by the MJCF
- `LICENSE` — upstream BSD-3-Clause license

The asset was imported from RIMKit commit `915a4e1`, whose copy derives from
`unitreerobotics/unitree_mujoco` revision
`ae6a8403e272733e9996ef59990880330496177f`. The RIMKit variant adds sole, toe,
and hand retargeting landmarks and enables self-collision for both rubber-hand
meshes. This RIM v6 copy excludes seven left-right-symmetric same-chain body
pairs whose visual SDF surfaces overlap structurally.

### Retargeting landmarks

The model includes `base` on the pelvis, `spine` on the waist-yaw body, bilateral
hip (`lp`, `rp`), knee (`lk`, `rk`), ankle (`la`, `ra`), shoulder (`ls`, `rs`),
elbow (`le`, `re`) and wrist (`lw`, `rw`) sites at their body origins. Wrist
sites belong to the wrist-yaw links; existing toe sites (`lt`, `rt`) complete
the 16 joint-of-interest tracking points. These massless sites preserve the
robot's joints, actuators, inertias and contact geometry. The installed
`get_humanoid_retargeting_profile("g1")` supplies the corresponding 29-joint
mapping for kinematic retargeting and dynamic tracking.
