# Hardware and architecture

## Robot Overview

| | |
|---|---|
| Height | 1.1 m |
| Mass | 35 kg target, battery included |
| Actuated DoF | 23 |
| Passive joints in the MuJoCo model | 20, all in the ankle linkages (centre pitch and roll, rod-end pivots) |
| Supply | 24 V, 37.2 Ah |
| Onboard computer | RDK X5, Linux RT, ROS2 |
| Real-time controllers | 2 x STM32H7 |
| Bus | CAN |

### System architecture

<img src="images/00-system-architecture.svg" width="100%" alt="System architecture">

### Actuator allocation

| Group | Joints | Actuator |
|---|---|---|
| Neck | yaw, pitch | AK80-64 |
| Core | yaw | AK80-64 |
| Each arm (x2) | shoulder pitch, shoulder roll | AK80-64 |
| | shoulder yaw, elbow | AK45-36 |
| Each leg (x2) | hip roll, hip pitch, knee | AK80-64 |
| | hip yaw | AK45-36 |
| | two ankle actuators driving the linkage (see [Preparing the Fusion model](02-prepare-fusion-for-export.md)) | AK45-36 |

Total: 13 AK80-64 (neck 2, core 1, shoulders 4, hips and knees 6) and 10 AK45-36 (shoulder yaw 2, elbow 2, hip yaw 2, ankles 4).

## Actuator specifications

Manufacturer pages: [AK80-64 KV80](https://www.cubemars.com/product/ak80-64-kv80-robotic-actuator.html), [AK45-36 V3.0 KV80](https://www.cubemars.com/product/ak45-36-v3-0-kv80-robotic-actuator.html).

| | AK80-64 KV80 | AK45-36 V3.0 KV80 |
|---|---|---|
| | <img src="images/00-ak80-64.png" width="80" alt="AK80-64"> | <img src="images/00-ak45-36.png" width="80" alt="AK45-36"> |
| Gear ratio | 64:1 | 36:1 |
| Rated voltage | 24 / 48 V | 24 V |
| Rated torque | 48 N·m | 8 N·m |
| Peak torque | 120 N·m | 24 N·m |
| Rated speed | 23 / 48 rpm | 40 rpm |
| No-load speed | 75 rpm | 52 rpm |
| Rated current | 7 A | 2 A |
| Peak current | 19 A | 6.5 A |
| Kv | 80 rpm/V | 80 rpm/V |
| Kt | 0.136 N·m/A | 0.11 N·m/A |
| Pole pairs | 21 | 14 |
| Inertia | 564.5 g·cm² | 181.9 g·cm² |
| Backlash | 0.18° | 12 arcmin |
| Back-drive torque | 4.7 N·m | 0.8 N·m |
| Weight | 850 g | 349 g |
| Dimensions | Ø98 x 61.9 mm | Ø55 x 56.5 mm |
| Encoder | Magnetic, 14 bit | Magnetic, 16 bit, inner and outer |
| Communication | CAN, UART | CAN, UART |
| Control modes | Servo, MIT hybrid | Servo, MIT hybrid |
| Operating temperature | -20 to 50 °C | -20 to 50 °C |
