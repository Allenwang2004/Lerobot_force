# FT-SCS / STS Servo Protocol (English Translation)

## 1. Servo Communication Protocol

The servo uses the FT-SCS custom protocol. With factory default serial settings, STS servos use a default baud rate of 1 Mbps over a TTL single-bus line, with 8 data bits, no parity, and 1 stop bit. The configurable baud-rate range is 38,400 to 1,000,000 bps. The default communication address (node ID) is 1.

- Protocol: FT-SCS custom protocol

## 2. Servo Memory Table Definition

If a function address uses 2-byte data, the low byte is at the lower address and the high byte is at the next address.

### 2.1 Version Information

| DEC Address | HEX Address | Function Name | Bytes | Initial Value | Access | Range | Unit | Description |
|---|---|---|---:|---|---|---|---|---|
| 0 | 0x00 | Firmware major version | 1 | - | Read-only |  |  |  |
| 1 | 0x01 | Firmware minor version | 1 | - | Read-only |  |  |  |
| 2 | 0x02 | END | 1 | 0 | Read-only |  |  | 0 indicates little-endian storage |
| 3 | 0x03 | Servo major version | 1 | - | Read-only |  |  |  |
| 4 | 0x04 | Servo minor version | 1 | - | Read-only |  |  |  |

### 2.2 EPROM Configuration

| DEC Address | HEX Address | Function Name | Bytes | Initial Value | Access | Range | Unit | Description |
|---|---|---|---:|---|---|---|---|---|
| 5 | 0x05 | Servo ID | 1 | 1 | Read/Write | 0-253 | ID | Unique master ID on the bus |
| 6 | 0x06 | Baud rate | 1 | 0 | Read/Write | 0-7 | N/A | 0-7 map to: 1,000,000(0), 500,000(1), 250,000(2), 128,000(3), 115,200(4), 76,800(5), 57,600(6), 38,400(7) |
| 7 | 0x07 | Reserved address | 1 | - | Read/Write | - | - |  |
| 8 | 0x08 | Response status level | 1 | 1 | Read/Write | 0-1 | N/A | 0: no response packet except for Read and PING; 1: all instructions return response packets |
| 9 | 0x09 | Minimum angle limit | 2 | 0 | Read/Write | 0-4094 | 0.087 deg | For multi-turn absolute position control, this value is 0 |
| 11 | 0x0B | Maximum angle limit | 2 | 4095 | Read/Write | 1-4095 | 0.087 deg | For multi-turn absolute position control, this value is 0 |
| 13 | 0x0D | Maximum temperature limit | 1 | 70 | Read/Write | 0-100 | degC |  |
| 14 | 0x0E | Maximum input voltage | 1 | - | Read/Write | 0-254 | 0.1 V |  |
| 15 | 0x0F | Minimum input voltage | 1 | 40 | Read/Write | 0-254 | 0.1 V |  |
| 16 | 0x10 | Maximum torque | 2 | 1000 | Read/Write | 0-1000 | 0.1% | Copied to address 48 (torque limit) on power-up |
| 18 | 0x12 | Phase | 1 | - | Read/Write | 0-254 | N/A | Special function byte; do not modify unless necessary |
| 19 | 0x13 | Unload condition | 1 | - | Read/Write | 0-254 | N/A | Bit=1 enables corresponding protection; bit=0 disables it |
| 20 | 0x14 | LED alarm condition | 1 | - | Read/Write | 0-254 | N/A | Bit=1 enables corresponding alarm flashing; bit=0 disables it |
| 21 | 0x15 | Position loop P gain | 1 | - | Read/Write | 0-254 | N/A | Proportional coefficient for motor control (1/4) |
| 22 | 0x16 | Position loop D gain | 1 | - | Read/Write | 0-254 | N/A | Differential coefficient for motor control (1/8) |
| 23 | 0x17 | Position loop I gain | 1 | 0 | Read/Write | 0-254 | N/A | Integral coefficient for motor control |
| 24 | 0x18 | Minimum startup force | 1 | - | Read/Write | 0-254 | 0.1% | Sets minimum startup output torque |
| 25 | 0x19 | Integral limit value | 1 | 0 | Read/Write | 0-254 | N/A | Max integral value = integral limit x 4; 0 disables integral limit; active in position modes 0 and 4 |
| 26 | 0x1A | Positive insensitive zone | 1 | 1 | Read/Write | 0-16 | 0.087 deg | Minimum step is one minimum resolution angle |
| 27 | 0x1B | Negative insensitive zone | 1 | 1 | Read/Write | 0-16 | 0.087 deg | Minimum step is one minimum resolution angle |
| 28 | 0x1C | Protection current | 2 | 511 | Read/Write | 0-2047 | 6.5 mA | Max settable current is 500 x 6.5 mA = 3250 mA |
| 30 | 0x1E | Angle resolution | 1 | 1 | Read/Write | 1-128 | N/A | Amplification factor of sensor minimum angle resolution |
| 31 | 0x1F | Position offset | 2 | 0 | Read/Write | 0-8191 | 0.087 deg | 0-2047 => 0-2047; 2048-4095 => 0 to -2047; 4096-6143 => 2048-4095; 6144-8191 => -2048 to -4095 (offset range -4095 to 4095) |
| 33 | 0x21 | Operating mode | 1 | 0 | Read/Write | 0-2 | N/A | 0: position servo; 1: constant-speed motor; 2: PWM open-loop speed; 3: step mode |
| 34 | 0x22 | Holding torque | 1 | 20 | Read/Write | 0-254 | 1% | Output torque after overload protection, e.g. 20 means 20% max torque |
| 35 | 0x23 | Protection time | 1 | 200 | Read/Write | 0-254 | 10 ms | Time threshold while output load exceeds overload torque, e.g. 200 = 2 s, max 2.5 s |
| 36 | 0x24 | Overload torque | 1 | 80 | Read/Write | 0-254 | 1% | Torque threshold that starts overload-protection timing, e.g. 80 = 80% max torque |
| 37 | 0x25 | Speed loop P gain | 1 | - | Read/Write | 0-254 | N/A | Speed-loop proportional coefficient in constant-speed mode (mode 1) |
| 38 | 0x26 | Over-current protection time | 1 | 200 | Read/Write | 0-254 | 10 ms | Max configurable is 254 x 10 ms = 2540 ms |
| 39 | 0x27 | Speed loop I gain | 1 | - | Read/Write | 0-254 | N/A | Speed-loop integral coefficient in constant-speed mode (mode 1) |

### 2.3 SRAM Control

| DEC Address | HEX Address | Function Name | Bytes | Initial Value | Access | Range | Unit | Description |
|---|---|---|---:|---|---|---|---|---|
| 40 | 0x28 | Torque switch | 1 | 0 | Read/Write | 0-2 | N/A | Write 0: torque off; 1: torque on; 2: damping output (damping force can be controlled via torque limit at 48); 128: calibrate current position to 2048 |
| 41 | 0x29 | Acceleration | 1 | 0 | Read/Write | 0-254 | 8.7 deg/s^2 | Servo accel/decel; 0 means maximum acceleration |
| 42 | 0x2A | Target position | 2 | 0 | Read/Write | -32767 to 32767 | 0.087 deg | Absolute position control; max corresponds to max valid angle; BIT15 is direction bit |
| 44 | 0x2C | PWM open-loop speed | 2 | 1000 | Read/Write | 0-1000 | 0.1% | Effective in PWM open-loop speed mode; BIT10 is direction bit |
| 46 | 0x2E | Running speed | 2 | Factory max speed | Read/Write | -32767 to 32767 | 0.732 RPM / 0.0146 RPM | Controls max motor running speed; BIT15 is direction bit; speed=0 means max speed by default, or stop depending on phase; speed unit selectable by phase |
| 48 | 0x30 | Torque limit | 2 | Max torque (16), default 1000 | Read/Write | 0-1000 | 0.1% | Can be modified in software to control stall torque output |
| 50-54 | 0x32-0x36 | Undefined | 1 | - | Read/Write | - | - |  |
| 55 | 0x37 | Lock flag | 1 | 1 | Read/Write | 0-1 | N/A | Write 0: unlock writes, EPROM writes are saved after power-off; write 1: lock writes, EPROM writes are not saved after power-off |

### 2.4 SRAM Feedback

| DEC Address | HEX Address | Function Name | Bytes | Initial Value | Access | Range | Unit | Description |
|---|---|---|---:|---|---|---|---|---|
| 56 | 0x38 | Current position | 2 | - | Read-only | - | 0.087 deg | Reports current absolute position; BIT15 is direction bit; in step mode (3), returns step difference between current and target positions, BIT15 is direction bit |
| 58 | 0x3A | Current speed | 2 | - | Read-only | - | 0.732 RPM / 0.0146 RPM | Reports current motor speed; unit depends on phase setting; BIT15 is direction bit |
| 60 | 0x3C | Current load | 2 | - | Read-only | - | 0.1% | PWM duty ratio currently driving the motor; BIT10 is direction bit |
| 62 | 0x3E | Current voltage | 1 | - | Read-only | - | 0.1 V | Current servo operating voltage |
| 63 | 0x3F | Current temperature | 1 | - | Read-only | - | degC | Current internal servo temperature |
| 64 | 0x40 | Async write flag | 1 | 0 | Read-only | - | N/A | Flag used with async write instruction |
| 65 | 0x41 | Servo status | 1 | 0 | Read-only | - | N/A | Corresponding bit set to 1 indicates corresponding error |
| 66 | 0x42 | Moving flag | 1 | 0 | Read-only | - | N/A | 1 while moving; 0 when target reached and stopped; remains 0 if target is not updated |
| 67 | 0x43 | Target position | 2 | 0 | Read-only | - | 0.087 deg | Current target position |
| 69 | 0x45 | Current | 2 | - | Read-only | - | 6.5 mA | Reports current motor phase current |
| 71 | 0x47 | Undefined | 2 | - | Read-only | - | - |  |

### 3.5 Factory Parameters

| DEC Address | HEX Address | Function Name | Bytes | Initial Value | Access | Range | Unit | Description |
|---|---|---|---:|---|---|---|---|---|
| 80 | 0x50 | Moving-speed threshold | 1 | - | Read-only | - | - | - |
| 81 | 0x51 | DTs (ms) | 1 | - | Read-only | - | - | - |
| 82 | 0x52 | Speed unit coefficient | 1 | - | Read-only | - | - | - |
| 83 | 0x53 | Minimum speed limit | 1 | - | Read-only | - | - | Unit: 0.732 rpm |
| 84 | 0x54 | Maximum speed limit | 1 | - | Read-only | - | - | Unit: 0.732 rpm |
| 85 | 0x55 | Acceleration limit | 1 | - | Read-only | - | - | - |
| 86 | 0x56 | Acceleration multiplier | 1 | - | Read-only | - | - | Effective when acceleration=0; if both multiplier and acceleration are 0, servo response is fastest |

## 3. Special Byte Explanations

### 3.1 Servo Phase

Bit positions / bit weights:

- BIT0 (1): Drive direction phase; (0) forward, (1) reverse
- BIT1 (2): Drive bridge mode; (0) brushless, (1) brushed, effective after reboot
- BIT2 (4): Speed unit; (0) 0.732 RPM, (1) 0.0146 RPM
- BIT3 (8): Speed mode; (0) speed=0 means stop, (1) speed=0 means maximum speed
- BIT4 (16): Angle feedback mode; (0) single-turn angle, (1) full-angle feedback
- BIT5 (32): H-bridge configuration / voltage sampling; (0) independent H-bridge / 1K high-voltage sampling, (1) integrated H-bridge / 1.5K low-voltage sampling / no current feedback
- BIT6 (64): PWM frequency; (0) 24 kHz, (1) 16 kHz
- BIT7 (128): Position feedback direction phase; (0) forward, (1) reverse

If multiple bits are set, the phase value is the sum of the bit values. Example: if original phase is 0 and servo runs in reverse, phase value becomes 128+1=129.

### 3.2 Servo Status

Servo status: 0 means normal, 1 means abnormal.

Bit positions / bit weights:

- BIT0 (1): Voltage status
- BIT1 (2): Magnetic encoder status
- BIT2 (4): Temperature status
- BIT3 (8): Current status
- BIT4 (16): ----
- BIT5 (32): Load status
- BIT6 (64): ----
- BIT7 (128): ----

If multiple statuses are present, the status value is the sum of active bits. Example: over/under-voltage plus over-temperature gives status value 4+1=5.

### 3.3 Unload Conditions

Unload condition: 0 means disabled, 1 means enabled.

Bit positions / bit weights:

- BIT0 (1): Voltage protection
- BIT1 (2): Magnetic encoder protection
- BIT2 (4): Over-temperature protection
- BIT3 (8): Over-current protection
- BIT4 (16): ----
- BIT5 (32): Load overload
- BIT6 (64): ----
- BIT7 (128): ----

If multiple bits are set, the unload-condition value is the sum of active bits. Example: enabling voltage and over-temperature protection gives 4+1=5.

### 3.4 LED Alarm Conditions

LED alarm condition: 0 means disabled, 1 means enabled.

Bit positions / bit weights:

- BIT0 (1): Voltage alarm
- BIT1 (2): Magnetic encoder alarm
- BIT2 (4): Over-temperature alarm
- BIT3 (8): Over-current alarm
- BIT4 (16): ----
- BIT5 (32): Load overload alarm
- BIT6 (64): ----
- BIT7 (128): ----

If multiple bits are set, the LED alarm-condition value is the sum of active bits. Example: enabling voltage and over-temperature alarms gives 4+1=5.
