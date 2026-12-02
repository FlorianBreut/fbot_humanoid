# CAD design in Fusion

The robot is modelled as a complete assembly in Autodesk Fusion, with every moving part as a solid body and the real actuators placed where they will be mounted.

![Front view](images/01-overview-front.png)

| Back | Three-quarter |
|---|---|
| ![Back view](images/01-overview-back.png) | ![Three-quarter view](images/01-overview-3q.png) |

## Workflow

1. Layout first. Height, joint positions (23 actuated DoF) and the actuator assigned to each joint are fixed before detailed design. The actuators drive the limb geometry, so the AK80-64 and AK45-36 are modelled first, one component each (exported as `ak80-64 v5.stl` and `ak45-36 v7.stl` in [cad/stl](../cad/stl)).
2. Actuators as linked references. Each limb part is designed around the actuator it carries. The actuators appear in the Fusion browser as linked components, so a change to the actuator model propagates to all instances.
3. One component per structural part, named by body area:

   | Prefix | Part |
   |---|---|
   | `E_C0` | Core (torso) |
   | `E_H0` | Head |
   | `E_A0` to `E_A3` | Arm links, shoulder to hand |
   | `E_L0` to `E_L4` | Leg links, hips to shin |
   | `E_AH_H`, `E_AH_L` | Ankle actuator arms (high and low side) |
   | `E_AL_H`, `E_AL_L` | Ankle linkage rods |
   | `F_L0`, `F_L1`, `F_L2` | Foot plate, foot-side rod-end blocks, centre ankle pivot |

   Left and right parts are mirrored copies of one component where possible (for example `E_L4_L v20(Mirror)`).
4. Solid bodies only. The ACDC4Robot exporter accepts solid BRep bodies and rejects surface and mesh bodies.
5. Mass properties. Fusion computes mass, centre of mass and the inertia tensor from the assigned material, and the exporter writes them to the MJCF. Every component needs a realistic material, and the actuator components their real mass (850 g for the AK80-64, 349 g for the AK45-36). Simulated dynamics are only as good as these inputs.

![Part design in the Fusion browser](images/01-part-design.png)

## Limbs

| Arm | Leg and ankle |
|---|---|
| ![Arm close-up](images/01-closeup-arm.png) | ![Leg close-up](images/01-closeup-legs.png) |

An arm is a 4-DoF chain: shoulder pitch, roll, yaw, elbow. A leg is a 6-DoF chain: hip roll, pitch, yaw, knee, then the ankle.

The ankle is a parallel mechanism. Two AK45-36 actuators sit on the shin and drive two rods that act on the foot, which pivots on a passive two-axis joint. The heavy actuators stay on the shin, which keeps the foot light. The mechanism forms closed kinematic loops, handled in [Preparing the Fusion model](02-prepare-fusion-for-export.md).

## Actuator layout and DoF

![Actuator locations and DoF](images/01-actuators-and-dof.png)

The blue volumes are the 23 actuators: 2 in the neck, 1 in the core (yaw between torso and hips), 4 per arm, 6 per leg.

## Outputs

| File | Content |
|---|---|
| [cad/fusion/FBot_Joints_parts_design.f3d](../cad/fusion/FBot_Joints_parts_design.f3d) | Design document: all parts and the linked actuator components |
| [cad/stl/](../cad/stl) | One STL per designed part, including the two actuator models |

The `.f3d` files open in Fusion with `File > Open > Open from my computer`. The actuator components are linked references.
