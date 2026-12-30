# Teleoperation Guide

A person controls the robot through the teleop service, `positronic teleop`. For the Harness the person is an
ordinary `RemotePolicy`: `cfg.policy.teleop` dials the socket of the service, as a model policy dials a model server.
A human trial runs through the same eval and records the same data as a model trial.

The service runs on the same machine as the run, or on another machine (see
[Run the service on another machine](#run-the-service-on-another-machine)). It serves three things:
- the WebXR page for the phone or the headset, on port 5005;
- a window on the laptop screen, on `http://127.0.0.1:5006/`;
- one session at a time, as a model server on a Unix socket, or on a host and a port.

The service prepares each session until the person presses Ready. Each session declares stock components in its
client stack:
- `end_on_field` ends the run when a reply carries the Complete or the Give up of the person;
- `hold_latest_commands` emits the latest operator commands on every tick until the next reply replaces them;
- `change_ee_frame` states the grip point `gripper` as the frame of the pose and of the target of each arm;
- `observation_codec` sends the task, the pose and the grip of each arm, and the camera images of the robot;
- `absolute_position_action` decodes a pose and grip for one arm. A two-arm session uses two instances in parallel,
  one for `action.left` and one for `action.right`. `end_command` gives the end of a trial to `end_on_field`.
- `encode_images` sends each camera image as JPEG. With the session parameter `video_bitrate`, `encode_video` sends
  each camera as an H.264 stream, and the service decodes it. With the session parameter `image_fps`, an
  `encode_in_background` for each camera encodes its JPEG image on a thread of its own (see Frame requests with no
  images).

The service keeps the state of the trial and the clutches. A frame carries a target pose and grip for each arm under
control. In ordinary teleop the frame is empty with all clutches off. A paused takeover instead sends a fixed
target and marks the step as a hold. The final frame carries only the end of the trial.
The operator's input stays in the service.

The plain form of the policy works too:

```bash
--policy=@positronic.cfg.policy.remote --policy.wire=websocket_unix \
  --policy.address=@positronic.cfg.policy.socket_address --policy.address.uds=<the socket that the service names>
```

`cfg.policy.teleop` adds a short infer timeout (10 s).

## Devices

| Device | Browser | Service config | Page |
|---|---|---|---|
| iPhone | XR Browser | `--webxr=@positronic.cfg.webxr.iphone` (http) | `http://<laptop>:5005/#key=<key>` |
| Android phone | Chrome | `--webxr=@positronic.cfg.webxr.android` (https) | `https://<laptop>:5005/#key=<key>` |
| Meta Quest | Oculus Browser | `--webxr=@positronic.cfg.webxr.oculus` (https, the default) | `https://<laptop>:5005/#key=<key>` |
| PlayStation VR2 | Chrome on the PC | `--webxr=@positronic.cfg.webxr.psvr2` (https) | `https://localhost:5005/#key=<key>` |

The PlayStation VR2 has no browser of its own. It connects to a PC through the PC adapter and SteamVR, and Chrome on
that PC opens the page. The address above is for a service that runs on the same PC; on another machine, use its
address.

The banner of `positronic teleop` prints the URL of the page, and the IPv4 address of each network interface with its
name. The URL has the pairing key only when the output is a terminal. A service log keeps its output, so there the
banner names the key file in place of the key. Use the address of the network that the phone or headset is on.
Open port 5005 in the firewall of the laptop. The video uses WebRTC on UDP ports that the laptop chooses.
Let UDP from the phone or headset in.

The headset and touch pages send controller data on a data channel of the video connection while the channel is open.
The next sample replaces a lost sample. When the channel is closed, the pages use the socket of the page.
Phone pose tracking always uses the socket and shows no video.

With no STUN or TURN server, the phone or headset must reach an address of the laptop, as on a LAN or a VPN.
`--webxr.ice_servers_file=<file>` gives the servers. The file is a JSON list in the form of `iceServers` in the browser:

```json
[{"urls": "stun:stun.example.org:3478"},
 {"urls": "turn:turn.example.org:3478?transport=udp", "username": "<user>", "credential": "<credential>"}]
```

The service reads the file when it starts, and sends the list to the page, so the page and the service use the same
servers. The file holds a credential, so the service refuses a file that all users can read, or that another user can
change. The service uses only the first STUN URL and the first TURN URL. It uses a `turns:` URL only over TCP.

The URL of the page has the pairing key in its fragment, `#key=<key>`. The page sends controller data and input only
with the key. A page with no key or a wrong key shows "This page is not paired". The page moves the key from its URL to
the browser storage, so a reload and later visits to `/` use the stored key. The service keeps the key in a file in the
temporary directory, one file for each port. So the key stays the same until the temporary directory is cleared, for
example at a reboot. `--webxr.pairing_key=<key>` sets the key. Over http, the key goes in clear text, so each device on
the network that sees the traffic can read it.
 With https, the browser warns about the self-signed certificate. [Data Collection](../../docs/data-collection.md) shows
how to accept the warning on the Quest.
The service makes that certificate and its key in the temporary directory, one pair for each port.
`--webxr.ssl_keyfile=<key> --webxr.ssl_certfile=<cert>` gives a pair of your own. The service refuses a TLS file that
another user can change, and a key that all users can read.

The robot moves `sensitivity` times the distance of the controller or the phone, and turns as it turns. The phone
configs set 2, and `oculus` and `psvr2` set 1. `--webxr.sensitivity=<x>` changes it.

## Controls

The service asks for Ready before each human trial. Ready comes only from the phone or the headset, because it
confirms that the person holds the controller. The window on the laptop offers only Cancel.

| Phase | Phone (teleop mode) | Quest (right controller) | PlayStation VR2 (right controller) | What it does |
|---|---|---|---|---|
| The trial waits for Ready | tap **Ready** | press B | press Circle (○) | Ready: the episode starts |
| The trial waits for Ready | tap **Cancel** (or Cancel in the window) | press the stick | press the stick | Cancel (see Limits) |
| The trial runs | tap **Control** | press A | press Cross (✕) | control on or off (the clutch) |
| Control is on | the slider | the trigger | the trigger | the grip |
| The trial runs | hold **Complete** for 1 s | hold B for 1 s | hold Circle (○) for 1 s | Complete: the episode ends |
| The trial runs | hold **Give up** for 1 s | hold the stick for 1 s | hold the stick for 1 s | Give up: the episode ends |
| An approve request waits | tap **Complete** | press B | press Circle (○) | Yes (see Help requests) |
| An approve request waits | tap **Give up** | press the stick | press the stick | No (see Help requests) |

When control comes on, the hand moves the robot from its current pose, so the robot does not jump. A turn of the hand
turns the gripper about its grip point. When the phone or the controller is not tracked for 0.5 s, control goes off.

While control of an arm is on, the service logs the hand pose and the target of the arm (`Hand pose: ...`). It logs
one line at each press of the clutch, one at each release, and one each 0.5 s between them. The episode does not
record these poses.

When control of an arm comes on, its grip holds at the last grip command of the arm in the trial. Before the first
command, it holds at the grip of the arm. The grip follows the trigger or the slider once they come within 0.05 of it,
or pass it. `--grip_catch=<x>` changes 0.05. So control that comes on with the trigger released does not open a closed
gripper.

### Take over from a model

Use `session_query(takeover=True)` for one arm or `session_query(takeover=True, arms="BIMANUAL")` for two.
Keep the right controller in view for one arm and both controllers in view for two. This mode requires a clutch.
With two arms, **A** takes, pauses or resumes both together. **X** does nothing. Each hand controls its own arm and trigger.
The rig waits for each headset reply before sending a command. A press uses the grip from that step.
A dropped reply ends the attempt. The headset service bounds the wait by its controller silence limit.
For a simulated takeover, set `Task.inference_charge` to `InferenceCharge.NONE`. The simulation clock stops during a headset call.
A real rig uses wall time.

1. Press **B** for Ready. The model starts. The headset shows **Model selected**.
2. Press **A** to take over. The headset shows **Operator selected**. Move the controller to correct the motion.
3. Use the trigger to catch the grip. Each takeover starts from the last grip command that `SwitchHold` sent.
   Before the first command, `SwitchHold` supplies the measured grip. A takeover requires this wrapper.
4. To reposition your hand, press **A** to pause. Keep each controller in view. The model stays out.
   The service fixes the target at the measured pose and keeps the last grip command.
   The arm can still move under load. Check the view before moving your hand.
   Press **A** to resume from the current arm pose. Catch the grip again.
5. To return control to the model, **tap B and release it**. The model can move the arm on release.
   Check for **Model selected**. You can hand back during a pause and take over again later.
6. To end the trial yourself, hold **B** for Complete or press and hold the right stick for Give up.
   The default is 1 second.
   Keep holding until the trial ends. A short tap of **B** can start the model.

The service must see the press and release within 300 ms, or half the configured hold time if shorter.
The device also checks the duration. If a gap in the samples can hide a longer press, the tap does nothing.
A release between the tap limit and a full hold does nothing. Keep holding until the trial ends.
While an approval request waits, **B** means Yes and the stick means No. Neither tap ends the trial or hands back.
Wait for the new controls before pressing again. The headset uses the prompt on the displayed video frame.
The phone in pose mode uses the prompt above the buttons. A press on the previous prompt cannot approve
a new request, start the next trial or hand back. Keep the whole headset panel in view. Wait for the live controls after
the waiting screen. If the panel is clipped, recenter it. If the service cannot match the video frame to a prompt,
wait for live video before trying again. If the arm follows your hand, you can still press **A** once to pause it.
You need a live prompt to resume. You can always hold the stick to give up.

The headset shows who controls the arm. The rig can hold a command at a switch.
During a pause, the manager keeps sending the fixed target and records `policy.log.manager.hold` as true.
The DAgger reader skips those steps when it extracts corrections. Use the same build for the service,
the console and the scripted headset. Reload the page after an update. Services without pause support
return control to the model on **A**. Rig clients through 0.4.20 drop the hold mark.
Use a client and a recording reader that preserve the mark (0.4.21 or later). Check a paused recording
before collecting training data.

The headset sends a missing pose when WebXR marks a grip position as emulated.
A missing required pose or button sample fails the trial, even during a pause or while the model drives.
So does a gap longer than `--silence_limit` (default 0.5 s). The run receives the error on a frame reply.
The headset counts each loss of a controller, and sends the count in each later sample.
So a loss fails the trial also when its sample does not reach the service.
A Ready press in the sample that shows a new loss does nothing. Press B again.
A gap with no samples is not a counted loss. WebXR can also leave an estimate unmarked.
Each new takeover session waits for Ready, including a reconnect.

### Take over with leader arms

Use the `SwitchHold` wrapper for leader arms too. Check the control names on the display.
On the [three-pedal controller](../cfg/hardware/pedal.py), the centre pedal is the clutch.
The right pedal confirms. The left pedal cancels. On Quest these controls are A, B and the right stick.
On PlayStation VR2 they are Cross, Circle and the right stick.

1. Press Confirm for Ready. The model starts.
2. Hold the clutch to take over. The model stops and each arm holds its target. Each leader travels by its motors
   to the joints of its arm, at most 0.5 rad/s and 1 rad/s² at each joint. Keep hands off the leaders until
   they arrive. The record marks this wait with `policy.log.manager.hold`. Each leader then goes free and its
   arm follows it.
3. Release the clutch to hold the arms again. Hold the clutch again to drive.
4. Tap Confirm to return the arms to the model on release. The same tap and hold times apply as above.
   Hold Confirm for Complete. If the controller has Cancel, hold it for Give up. Neither hold hands back.

For a pedal approval, keep the whole prompt on screen. If you scroll down to the cameras,
scroll back to the request and wait for the prompt to appear again.
Release the answer pedal before pressing it again. A loss of the pedal, or of a leader that the arm follows, fails the trial.

If the station also uses **Space**, releasing the pedal cannot cancel a key hold. Press **Space** again to stop
following or cancel the countdown. Release the pedal and press it again to resume.

### Leader arms with no pedal

Run `positronic teleop --webxr=None` with `--leaders` and no `--pedal`. The keys of the window then give the controls:

| Key | Press | Hold |
|---|---|---|
| **Space** | The clutch holds after a countdown. The next press releases it at once. | |
| **Enter** | Ready, Yes to an approve request, or tap to hand back during a takeover | Complete |
| **Escape** | Cancel, or No to an approve request | Give up |

The window must have the focus. Losing focus cancels a tap or hold. The page sends the keys 10 times a second.
When no keys come in the silence limit, for example from a closed page, the clutch key goes off and the arms stop. A
new press of Space turns the clutch on again. Wait for the window to offer the countdown before restarting.
A press to release the clutch cannot start a new countdown after handback.

### The headset and leader arms in one service

Run `positronic teleop` with the headset, `--leaders` and `--input_per_session=True`. Each session then picks its input
with the session parameter `teleop_input`: `HEADSET` or `LEADERS`. A session that names none uses the headset. The
leaders take the controls from `--pedal`, or with no pedal, from the keys of the window. In a trial, only the samples
of its input count. So a pedal press does nothing in a headset trial, and a headset press does nothing in a leader
trial. The contact buzz acts only in a headset trial.

The service opens the leaders for the first leader session, also for a warm-up session. A headset session never waits
for them. The service drives each leader to rest by its motors, then sets it idle and closes it, when a headset session
starts, when no leader session comes for 5 minutes, and when the service stops. A leader that is not at rest keeps the
leaders open, so that it does not fall, until the next of these. Keep the hands off the leaders while they travel to
rest. A service with leaders and no headset opens them when it starts, and drives them to rest when it stops.

### Record operator terms

If an agreement covers every operator using this service, set `POSITRONIC_INTERVENTION_LICENSE` in the
environment of `positronic teleop`. The episode records the exact value in `inference.policy.manager.server.license`.
Remove the variable before an operator outside the agreement takes over. Restart the service between runs
after a change. The service states no license by default. A run cannot supply one in its query.

### Two arms

A session with `arms=BIMANUAL` drives two arms, for example the bimanual YAM. The left controller drives the left arm,
and the right controller drives the right arm. Outside takeover mode each arm has its own clutch. The other controls stay on the right
controller, as for one arm.

| Phase | Quest (left controller) | Quest (right controller) | What it does |
|---|---|---|---|
| The trial waits for Ready | | press B | Ready: the episode starts |
| The trial waits for Ready | | press the stick | Cancel (see Limits) |
| The trial runs | press X | | control of the left arm on or off |
| The trial runs | | press A | control of the right arm on or off |
| Control of the arm is on | the trigger | the trigger | the grip of the arm |
| The trial runs | | hold B for 1 s | Complete: the episode ends |
| The trial runs | | hold the stick for 1 s | Give up: the episode ends |
| Each phase | press or hold Y | | the camera and the panel (see Cameras) |
| Each phase | press the stick | | the place of the panel (see Cameras) |

When the left controller is not tracked for 0.5 s, control of the left arm goes off. The right arm does the same with
the right controller. The headset video shows the control state of each arm on its own line, for example
`Left on (X: off)` and `Right off (A: on)`. When no controller data comes in the silence limit, the line gives the
cause, for example `Control off: connection lost (A: on)`. Control stays off when the data comes again, until a press of
A or X. The service logs each change of the phase and of control, with its cause. The window and the phone page show
"Control on" while control of at least one arm is on.

A phone drives one arm with pose tracking or [touch controls](#touch-controls-on-a-phone).
In a pose-tracking takeover the screen shows **Take over**, **Pause** or **Resume**. Use **Tap for model** to hand back,
or hold it for the time shown to complete the task. A cancelled handback gesture stops the attempt.
For a leader takeover, the phone acts as the pedal. Hold the clutch to drive and keep hands off during alignment.
In a one-arm session, the left controller drives no arm.

In an ordinary trial, the phone shows the phase above its buttons. It colours Control green while control is on and grey while it is
off. The B button is labelled with what it does: Ready, or Complete while the trial runs. It pulses orange while the
trial waits for Ready, and it is green while the trial runs. At each new trial and at each end the page opens the grip
slider, so a closed gripper does not close again at the next Control.

The Quest shows the phase, the task and the control state on its video. While a trial waits for Ready, the video shows
no task. From Ready to the first frame request of the run, the video shows "Trial starting: waiting for the robot" and
no control state. The control state of an arm is on green while control is on, and on yellow while it is off. The window
on the laptop shows the same state, and the control state.

The headset page sends controller data only in VR, so outside VR a press of B does nothing. `tracked` in `GET /status` of the
window and in the page state is false when no controller data came in the silence limit (0.5 s). While a trial waits
for Ready or runs, the window and the headset page show a notice when `tracked` is false. To send controller data again:
1. On the headset page, press ENTER VR.
2. If the button shows EXIT VR, press it, reload the page, and press ENTER VR again.

While a trial waits for Ready, the service shows a dialog with a sound on the screen of its computer. The dialog
comes also when the window is not open, and the service closes it when the wait ends. On macOS the service uses
`osascript` and `afplay`, and the dialog is in the centre of the screen. On Linux it uses `zenity` on `DISPLAY`, and
plays the sound with `paplay`. The window manager puts the dialog, for example in the top left corner.
`--notice.sound=<file>` changes the sound, and `--notice=None` turns the notice off. A session with the session
parameter `remote` shows no dialog and plays no sound, because its teleoperator is away from that screen.

A run can open a warm-up session before its episodes, with the session header `positronic-session-purpose: warm-up`.
A warm-up session starts no trial and does not wait for Ready. It opens at once. Only the dialog shows the heads-up: "A run with a teleop
episode is starting. The episode comes later." The window, the headset and the phone page show "Waiting for a trial".
The heads-up stays until a trial waits for Ready, or for 30 min at most (`--heads_up_limit`, in seconds). A press of B
in the heads-up does nothing.

A Linux service that runs as a user other than the user at the screen shows the dialog only with `DISPLAY=:0` and an X
grant from the session at the screen: `xhost +SI:localuser:<user>`. The sound of `paplay` then plays nowhere, because
only the user at the screen has the sound output.

### Touch controls on a phone

Touch needs one arm, a clutch, a camera and a browser with WebRTC and video frame callbacks.
Open the phone URL with its pairing key. Tap **Use touch controls**, then **Ready** to start the trial.
A model may start moving the robot at Ready. The phone shows whether **you** have control.

1. Wait for live video and the gripper reading. Tap **Take control**.
2. Drag on the pad to move across the work surface. Release the pad to stop steering. Hold **Up** or **Down**
   to change height. Use **Open grip**, **Close grip** or the slider. You can steer and change the grip together.
3. **Pause** holds the measured arm pose and last grip command. You still have control. **Resume** starts from
   the current pose. Press the motion controls again to move.
4. **Release control** stops sending commands, even while paused. In standalone teleop the robot keeps its last
   target. In DAgger the model can move immediately. Tap **Take control** to drive again.
5. Hold **Complete** or **Give up** to end the trial. During approval requests see [Help requests](#help-requests).

For tilt steering, tap **Enable phone tilt** if shown. Allow motion access. Your browser can require trusted HTTPS.
At a comfortable angle, press and hold **Hold to tilt phone**. Tilt from that angle to move. Release to stop.
If the phone has no recent angle, release the button, move the phone slightly and hold again.
Both steering methods keep the gripper orientation fixed.

A camera switch or a video stall of 0.75 s pauses your movements. Wait for fresh video before resuming.
When you do not have control, losing video does not stop a model. Hold **Give up** to end the trial.
Switching windows, losing tracking or dropping the connection ends the trial. A new trial needs Ready again.

For DAgger with `SwitchHold`, keep `takeover=True` so the service receives the last grip command.
The touch buttons work the same either way. Update the client and service together and reload the phone page.

### Control mode

By default, the arm commands of the teleoperator carry no control mode, so each arm runs its native law. The native law
of the Franka is a stiff position loop. In that loop, the driver keeps the fingers above the bottom side of the
workspace box, so the teleoperator cannot reach a low or flat object. On a Franka with a workspace box, start the service
with the DROID impedance:

```bash
uv run positronic teleop --control_mode=@positronic.cfg.hardware.roboarm.DROID_IMPEDANCE
```

Each arm command of each session then carries this mode, also after a takeover from a model. The fingers can press as
far below the bottom side as the box allows. The arm feels softer, and it can follow the hand with more lag. The YAM,
the Trossen, the SO101 and the Kinova take no control mode, and their drivers refuse a command with one. So do not set
it on a service that drives them.

### Contact buzz

The Quest controller of an arm under control buzzes when a contact of the arm starts. A contact starts by the force rule
or by the lag rule. `--contact_force=<newtons>` turns on the force rule, and `--contact_lag=<metres>` turns on the lag
rule. The service has no buzz when both are unset. The force rule needs the wrench of the arm, so use it only on a robot
whose driver estimates the wrench. The Franka driver does, and the YAM driver does not. On the Franka, use both rules,
for example `--contact_force=12 --contact_lag=0.02`. On the YAM, use `--contact_lag` only.

By the force rule: the force on the gripper changes by more than `contact_force` within `--contact_window_sec` (0.3 s by
default), and the change is still at least `contact_force` `--contact_hold_sec` later (0.1 s by default), and does not
fall below half of `contact_force` in the time between. The force estimate of the
Franka drifts slowly with the pose and the speed of the arm, so only a fast change counts. When the arm accelerates, the
estimate changes by about 10 N for a short time, so a change that does not hold gives no buzz. A push that holds gives
one buzz. A release gives no buzz: it is a change that brings the force nearer to the force before the last contact.

By the lag rule: a press on a table or a book makes almost no change of the force on a Franka, but the arm stays behind
its target. So a contact also starts when the target stays `--contact_lag` or more below the arm for
`--contact_lag_hold_sec` (0.3 s by default), while the arm moves toward the target slower than `--contact_approach`
(0.025 m/s by default), as a mean over `--contact_approach_sec` (0.1 s by default). A block keeps its start over
`--contact_bridge_frames` frames with no block (2 by default), so a frame rate of the rig far from 100 Hz needs another
value. `--contact_lag_down` is the cosine of the largest angle from straight down to the direction of the target (0.9 by
default, about 25°). The contact ends after `--contact_lag_hold_sec` with no lag of this kind.

An arm buzzes again only `--contact_gap_sec` after its last buzz by either rule (1.5 s by default). No buzz comes for
`--contact_after_error_sec` after an arm error (1.5 s by default). An arm error is an ERROR status of the arm, or a
wrench that reads the same for `--contact_frozen_sec` (0.1 s by default) with the force rule on. A Franka estimate
differs in each reading. A collision stop of the Franka freezes its state for about 0.5 s, and the force
then starts again near zero. An arm error also clears the force before it, so the drop after a stop gives no buzz.

With a rule on, each session asks for the status of each arm. With the force rule on, it also asks for the wrench of
each arm. The service logs each contact with the rule that started it, and with
the change of the force or the lag. Set the values on the rig.

### Help requests

A run can make the teleop service a helper of a selector, for example the manager of `Dagger`. The base of the
selector can then ask for help (see [the help doc](../policy/docs/help.md)). `HelpFields` in `protocol.py` is a codec of
the client stack. It records the hold state and carries two help fields:

| Field | Direction | Value |
|---|---|---|
| `control.waiting_help` | frame request | The JSON of the `WaitingHelp`: the `Help` that waits and its number `n`. It is absent while no request waits. |
| `answer` | frame element | An `AnswerPress` with `answer` (`yes` or `no`), `time` and the `n` of the request. The commands keep it as the reserved field `answer`. |

The headset and touch video show the request. On the headset, use the buttons in the controls table.
On touch, wait for a new camera image with the request. Tap **Complete** for Yes or **Give up** for No.
In phone pose mode, read the question in the station window. Check that its number matches the number on the phone.
Keep the question in view to enable **Yes** and **No**. If the station stops updating, you can still tap **Pause** or hold **Give up**.
An earlier press cannot answer the request, even if you hold the button.

The example below uses `--policy=.dagger` in MuJoCo with an ordinary helper session.
With `takeover=True`, use **A** to pause and tap **B** to hand back in step 6.

1. Press B: Ready. The trial starts.
2. The base asks to approve. The robot holds. The headset shows "Help request" on red, the reason of the request, and
   "Press B: Yes. Press the stick: No".
3. When the headset loses the connection, the request still waits and the robot still holds.
4. Press B for Yes, or press the stick for No. The press does not hold, so it does not end the trial. The base gets the
   answer and drives again.
5. The base asks for a takeover. The headset shows "Control on: help. Control off: hand back". Press A, and drive.
6. Press A again to hand back. The base gets the hand back and drives again.

While an approve request waits, a press of B or of the stick is an answer and nothing else. The headset then does not
show "Hold B: Complete". While no request waits, or while a takeover request waits, each button does what the table
above says. A press counts only when the next frame request holds the request that the headset showed, with the same
`n`. Each frame element after a press carries that press, so a dropped element loses no answer. The selector ends only
the request with the `n` of the press. So a frame element that comes late, after its request ended, answers no other
request.
`test_a_person_answers_and_helps_on_the_headset_in_the_steps_of_the_guide` in `tests/test_service.py` runs these steps.

## Cameras

A run records the union of two camera sets:
- the training set, which a model trains on;
- the operator set, which the person sees.

Conversion for training picks its own keys from the recording.

- The eval names the recorded cameras in its `camera_dict`.
- The session parameter `cameras` names the cameras that the person sees, in that order (see Session parameters).
- A session that names no cameras gets the cameras of the station. Name them once when you start the service:
  `positronic teleop --cameras='["image.exterior", "image.wrist"]'`. Each name must be a camera that the runs of the
  station send, or the run fails at its first frame. With neither, the person sees no camera. A session that names
  `headset_camera` must also name `cameras`.
- The window shows the cameras of the policy in a grid, each with its name.
- The headset video shows all the cameras of the session. The main camera fills the left part. A column on the right
  shows each other camera, with its name. The teleoperator's last choice sets the main camera. With no choice, the
  session parameter `headset_camera` sets it, else the first camera. The choice holds over the trials.
- The panel in the headset has the aspect of the video: 4:3 for one camera, 2:1 with the column. It is 2 m from the
  head and 50° wide.
- The panel stays in its place in the room, so a turn of the head shows other parts of it. At the start of the AR
  session, the page puts the centre of the panel on the line of view of the head, also up or down. The panel faces
  the head, and its top edge is level. A press of the stick on the left controller puts it in the centre of the view
  again. A recenter of the headset does the same.
- One camera can show in stereo. The session parameter `stereo_camera` names it, and
  `positronic teleop --stereo_pitch_deg=<degrees>` gives its pitch below the horizontal. The run feeds the stereo
  pairs of that camera to the window of the service with `positronic.teleop.stereo.StereoFeed`, on the websocket
  `ws://127.0.0.1:5006/stereo`. The window binds the loopback address and refuses a browser page, so only a process on
  the same host feeds pairs. `positronic.teleop.stereo.connect_stereo_feed` connects a feed in the world of the run to
  the driver of its camera, which must be a `StereoSource`: a ZED on `SLCamera` or on `ZedUvcCamera`. It refuses
  another driver, for example the one of a RealSense D405. A ZED X One (`SLCamera` with `mono=True`) refuses a
  connected feed when the world starts. A run that reads a camera through a switch of its own, so that no
  observation names the camera, connects the feed to the driver with `connect_stereo_source`. A run that changes
  which camera an image name reads sends each feed the new name of its camera on `camera_name`, and the feed connects
  again under that name. The feed takes no part in a recording. The feed connects to the window at
  the start of the run. While a session that names its camera is open, the window tells the feed to turn the stereo
  pairs on, and the driver then retrieves the second eye. At other times, and while the feed has no connection to
  the service, the pairs are off. So a run with a feed and no stereo session, for example a policy eval, does not
  retrieve the second eye. A ZED camera whose rig config sets `right_size` still reads the right view on each grab,
  whatever a teleop session asks. While the headset shows that camera, the video has its left eye and its right eye
  side by side, each with the same text, and the column on the right. The page shows each eye its own half. The image
  of each eye fills the field of view of the camera, 2 m from the head. Each image is moved from the centre of the
  panel as its eye is moved from the middle of the eyes, also when the head leans to a side. The page reads the eye
  positions from the headset each time it places the panel. So a point far from the camera shows far away. When the
  teleoperator selects another camera, the view is mono, and the column shows the left eye of the stereo camera. A
  session that names a stereo camera fails at its start when no stereo pair of it comes within 5 s. A session that
  names none is mono and needs no feed.
- The headset page (before Enter AR) shows the state of the cameras: each camera, a green dot on each camera whose
  images came in the last 30 s (also between trials), and the camera that the headset shows. During a takeover only
  images received in the last 2 s of this trial count, starting with an empty list at Ready.
- In the headset, Y on the left controller works the video panel. On the PlayStation VR2 it is Triangle (△). A press
  of Y makes the next camera whose images come now the main camera. A hold of 1 s cycles the panel: on black with the
  camera, on black with the camera and no task (the control line and the hints stay), the text alone over the room
  (the service then sends the view with no camera, and the page shows black as clear), and hidden. A page that loads
  starts on black with the task, and the stage holds over the trials. The bottom of the view names the camera, the
  use of Y and the use of the left stick, with the Quest names as for B and A.
- The touch page shows one camera at a time. Tap a camera name below the video to select it.
  Touch uses the numbered mono images even on a stereo camera. A delayed stereo pair cannot refresh the view.
- Each frame request carries the camera images at 640 x 480, as JPEG. A camera with another aspect gets black bars.
- A session that sets `video_bitrate` sends each camera as an H.264 stream in place of JPEG. H.264 sends only the
  changes between frames, so each frame request is smaller. Set `video_fps` to the frame rate of the cameras. Such a
  session asks for frames at most `video_fps` times a second, so the target of the robot updates at most that often.
- Frame requests with no images: the client asks for one frame at a time. Each frame request carries the camera
  images, so the client resizes and encodes them before it sends the request. On a slow computer that encode takes
  longer than the rest of the request, and the target of the robot updates only once for each encode. A session that
  sets `image_fps` encodes the image of each camera on a thread of its own, at most `image_fps` times a second. A
  frame request then does not wait for the encodes. It carries the newest image of each camera that no other request
  carried, or no image, and the headset keeps the last images. An image comes to the service with the frame request
  after its encode, so it can wait up to one step of the run. The encodes of the cameras run at the same time, so
  on a computer with free cores an image waits less for its encode. Set `image_fps` to the frame rate of the headset
  video (30), or lower to use less of the processor. It applies to JPEG only, because each H.264 frame must reach the
  service.
- `positronic teleop` sends the headset video at up to 30 frames per second, as one WebRTC video track.
  `--webxr.video_fps=<frames per second>` changes the frame rate. The bit rate starts at 2 Mbps and follows the
  estimate of the headset browser between 1 and 3 Mbps, so a slow Wi-Fi lowers the quality.
  `--webxr.video_start_bitrate`, `--webxr.video_min_bitrate` and `--webxr.video_max_bitrate` change these bit rates,
  in bits per second.
- The H264 encoder uses the libx264 preset `--webxr.video_preset`, `medium` by default. A faster preset takes less CPU
  time and gives less quality at one bit rate. `--webxr.video_vbv_frames=<frames>` caps the size of each frame, also a
  keyframe, at that many frame times of the bit rate. With no cap, a keyframe can be 20 times as large as the other
  frames, and on a slow link it freezes the video.
- `--webxr=@positronic.cfg.webxr.oculus_stereo` sets the video for one camera in stereo: 5 Mbps, the preset
  `veryfast`, and a cap of 2 frames.
- Each 5 s the service logs the video that the headset page shows: the frames, the age of a frame from the encoder
  to the page, and the stalls (`Video over WebRTC: ...`). The same line gives the counts since the connect (lost
  packets, keyframes, freezes) and the RTT and the path (`host`, `srflx` or `relay udp`) of the selected candidate
  pair.
- The service logs each start of the H264 encoder with its target bit rate (`The video encoder starts with a
  keyframe at ...`). The encoder starts again, with a keyframe, when the bit rate moves by half of its rate or more.
  A smaller move keeps the rate of the encoder.

## Collect demonstrations in MuJoCo

1. In terminal 1, start the service. For an iPhone:

   ```bash
   uv run positronic teleop --webxr=@positronic.cfg.webxr.iphone
   ```

2. In terminal 2, start a run of 20 trials. For touch controls, include
   `--inference_charge=none --max_real_time_factor=1` as shown. For pose tracking, omit these two flags.

   ```bash
   uv run positronic eval run \
     --eval=@positronic.cfg.eval.sim.positronic.stack_cubes_collect --eval.seed=1 \
     --policy=@positronic.cfg.policy.teleop_collect \
     --inference_charge=none --max_real_time_factor=1 \
     --output_dir=~/datasets/stack_cubes_demos
   ```

   - `stack_cubes_collect` is `stack_cubes` for a person: 20 trials, with 120 s for each trial. The time before
     Ready does not count. Change them with `--eval.trial_count` and `--eval.timeout`.
   - It records four cameras: `image.exterior` and `image.wrist` for training, and `image.wrist_upright` and
     `image.handcam_right`. `teleop_collect` shows `image.exterior`, `image.wrist_upright`, `image.handcam_right` and
     `image.wrist`, in that order.
   - Seed `N` runs the scenes `N` to `N + 19`. So that sessions do not repeat a scene, move the seed of each session
     on by the trial count (1, 21, 41, ...), or leave out `--eval.seed` to get a random scene for each trial. Use a new
     `--output_dir` for each session too.

3. Open the phone URL that the service prints, with its key. Tap **Use touch controls**.
   For pose tracking, tap **ENTER VR** instead, allow the camera and motion sensors and hold the phone upright.
4. For each trial:
   1. Tap **Ready**. For touch, wait for a new camera image and the gripper reading.
   2. Tap **Take control** to use the [touch controls](#touch-controls-on-a-phone). Tap **Pause** to hold.
      In pose tracking, tap **Control** and move the phone. Use the grip slider. Tap **Control** again to pause.
   3. Hold **Complete** for 1 s if you did the task. Otherwise hold **Give up** for 1 s.
   4. Wait for the simulation to reset before you tap **Ready** again.

If the phone keeps pausing for live video, check the simulation's rendering speed.
Rendering four views on a CPU can leave too long a gap between pictures. Use a machine with GPU rendering.

The run ends after its last trial. Press Ctrl-C in terminal 2 to end it earlier.

## Collect demonstrations in MolmoSpaces

`pick_mini_collect` runs the pick mini benchmark of the MolmoSpaces suite v2. It leaves out each episode that hides
the start grasp site from the right shoulder camera. It gives each episode 120 s in place of the benchmark horizon.
It drops the object image points sensor of MolmoSpaces (`--eval.with_object_image_points=False`), which renders a
segmentation mask for each camera at each step and which no recording uses. So each step runs about 35 ms faster.
Use it for demonstrations only, not for a scored eval.

```bash
uv run positronic eval run \
  --eval=@positronic.cfg.eval.sim.molmo.pick_mini_collect \
  --eval.episodes='[367,468,472,486,508,521,650,663,703,787]' \
  --policy=@positronic.cfg.policy.teleop_molmo \
  --output_dir=~/datasets/molmo_pick_demos
```

- No eval that the competition scores has the 10 episodes of the example, or their houses. Their physics runs
  fast. `@positronic.cfg.ds.sim.molmo_pick_demos` holds one demonstration of each.
- `--eval.horizon_sec` changes the horizon of each episode. Leave out `--eval.episodes` to run all the episodes that
  the config selects.
- `teleop_molmo` shows `image.exterior`, `image.exterior_2` and `image.wrist`. The eval puts each shoulder camera in
  one exterior slot at random, so the person sees both.
- `teleop_molmo` sets `operator_position` to `BACK`, as `teleop_collect` does.

Start `positronic teleop` first, as in MuJoCo.

## Collect demonstrations on the bimanual YAM in ABC

`teleop_yam` drives the two arms of the bimanual YAM. It shows `image.exterior`, `image.wrist_left` and
`image.wrist_right`: the cameras of the ABC eval and of `cfg.embodiment.yam_bimanual`. It sets `operator_position` to
`BACK`: stand behind the arms and look the way they look, so that the left arm is on your left.

1. Start `positronic teleop` with the Quest config, as in MuJoCo.
2. Start a run of the ABC task `put_plastic_bottles_in_bin`:

   ```bash
   uv run positronic eval run \
     --eval=@positronic.cfg.eval.sim.amazon_abc.put_bottles --eval.timeout=120 \
     --policy=@positronic.cfg.policy.teleop_yam \
     --output_dir=~/datasets/abc_bottles_demos
   ```

   The first run prepares the ABC environment and its assets, which takes some minutes.
3. In the headset, press B for Ready. Press X and A to turn on control of the left arm and the right arm. Use the
   two triggers for the two grips. Hold B for 1 s for Complete.

A rig run uses the same policy, with the eval of the rig in place of `amazon_abc`.

## Collect demonstrations on the Trossen WidowX AI

`teleop_trossen` drives the two arms of `cfg.embodiment.trossen`, as `teleop_yam` drives the YAM: stand at the near
edge of the table. The arms face each other across it. It shows the same three cameras. It sets `hand_cutoff_hz` to 5,
which takes the shake of the hand out of the target and lags the hand by 32 ms. The embodiment also records
`image.exterior_2`. The station's environment names the USB serial of each D405 camera in `TROSSEN_TOP_D405_SERIAL`,
`TROSSEN_BOTTOM_D405_SERIAL`, `TROSSEN_WRIST_LEFT_D405_SERIAL` and `TROSSEN_WRIST_RIGHT_D405_SERIAL`.

1. Start `positronic teleop` with the Quest config, as in MuJoCo.
2. Start a run on the station, with the address of each arm controller:

   ```bash
   uv run --locked --extra hardware --extra trossen positronic eval run \
     --eval=@positronic.cfg.eval.real.trossen.bimanual --eval.trial_count=10 \
     --eval.embodiment.left_ip=192.168.1.5 --eval.embodiment.right_ip=192.168.1.4 \
     --policy=@positronic.cfg.policy.teleop_trossen \
     --output_dir=~/datasets/trossen_demos
   ```

   Each trial moves both arms to `TROSSEN_NOMINAL_JOINTS` and opens the grippers before Ready. At the end of the run
   the arms go back to their rest pose, because the controller holds an arm only there.
3. In the headset, use the controls of the bimanual YAM.

### Tool rotation

At rest each gripper points across the table, so in a wrist view a roll of the hand pitches the gripper. With tool
rotation on, while the headset shows the wrist camera of an arm, a turn of the hand turns the gripper of that arm about
its own axes. So a roll of the hand rolls the gripper about its approach axis. A shift of the hand stays in the world
mapping. The other arm, and both arms in each other view, keep the world mapping. When the view changes while control
is on, the new turn mapping starts at once from the last target, so the target does not jump. The shift axes stay as
the clutch set them. The control line of each arm names its turn mapping: `tool` or `world`. `positronic.teleop.clutch.TOOL_AXES` puts the controller axes on the gripper
frame of the Trossen model.

Tool rotation is off by default. Turn it on for the service with `positronic teleop --tool_rotation=True`. Turn it on
for one run with `--policy=@positronic.cfg.policy.teleop_trossen_tool` or `--policy.address.query.tool_rotation=true`.
The session parameter goes before the setting of the service.

## Time a run with no person

`positronic.teleop.scripted_headset` does the trials in place of the person and the headset. It connects to the page
of the service, and sends a sample of the right controller at 72 Hz, as a Quest does. In each trial it presses
Ready, turns control on, and moves the hand on a circle of 5 cm for 20 s. Then it holds B for Complete.

1. Start `positronic teleop`.
2. Start a run with `--timing=True`, for example the MuJoCo run of 2 trials with `--eval.trial_count=2`.
3. Start the scripted headset with the same number of trials:

   ```bash
   uv run python -m positronic.teleop.scripted_headset --page='https://127.0.0.1:5005/#key=<key>' --trials=2
   ```

   `--page` is the page URL that the banner of the service prints, with its pairing key. Use `127.0.0.1` as the host.

4. After the run, read the report: `positronic eval timing-report --run_dir=<the output_dir of the run>`.

`--rate_hz`, `--trial_sec`, `--radius` and `--circle_sec` change the samples and the motion. When the service runs
with `--webxr.video_fps`, give the scripted headset the same `--view_fps`. The scripted headset holds each button until
the page shows the effect of the press. Then it releases the button for at least `--min_hold_sec` (0.2 s): raise it on a
loaded machine. A press that the page does not show within `--response_sec` (1 s) is released and pressed again. Raise
`--response_sec` on a loaded machine too. Use `http` in `--page` for a phone config of the service. The scripted headset does not check the
self-signed certificate of the page.

For a single-arm [takeover](#take-over-from-a-model), start the scripted headset while the assigned trial waits
for Ready. Run both on the same host and build. Use the loopback page URL so the script and service share
the monotonic clock for tracking and image expiry. Isolate the assigned trial on the service until
the script exits. Use `--trials=1 --handoffs=2` for two corrections in one trial. The script supplies the controller input.
Configure DAgger on the run itself. On hardware, use the rig owner's approved motion settings and keep a supervisor
at the stop through the return motion.

The script presses Ready and waits for all camera feeds: 2 s for the first image of each camera, and `--response_sec`
for the page to show it. It leaves the model selected for
`--model_sec` before each correction and after the last handback. A selects the operator. The hand moves on its
circle for `--trial_sec`, then a short B tap selects the model on release. The script sends each press once.
Before Ready, the script checks the assignment and pause support. If another trial replaces the assignment,
the old Ready press cannot start it. Each period of the sender and the view
must be shorter than half the tap limit. Ordinary timing runs refuse a takeover. Both modes require a current prompt
identifier before Ready. An unconfirmed switch, a pause, an approval request, lost tracking
or a missing camera stops the script. After the last interval it holds B for Complete, without
a new press that could approve a request or ready another trial. The service sets the hold duration.
A trial can also end on a disconnect. Check the verdict and `eval.policy_end` in the original recording.
Check `policy.control.source` and measured motion to confirm which corrections reached the arm.

## Session parameters

The run sets the parameters of its session in the query of its address. The service takes no session parameters, so
one service serves runs with different parameters. A parameter that the run does not set has the default of
`positronic.teleop.protocol.SessionParams`.

| Parameter | Value | Default |
|---|---|---|
| `operator_position` | a member of `positronic.teleop.clutch.OperatorPosition`, for example `BACK`, or `None` for UMI mode, where control is always on and the hand pose is the robot pose | `FRONT` |
| `arms` | a member of `positronic.teleop.protocol.Arms`: `ONE` for one arm, on the right controller, or `BIMANUAL` for two arms (see [Two arms](#two-arms)) | `ONE` |
| `takeover` | take, pause or resume control with the right clutch and tap B to hand back (see [Take over from a model](#take-over-from-a-model)) | `False` |
| `remote` | the teleoperator is away from the computer of the service, so the dialog of the trial and of the heads-up does not show there | `False` |
| `teleop_input` | a member of `positronic.teleop.protocol.TeleopInput`: `HEADSET` or `LEADERS`, the input that drives the arms. The service refuses an input that it does not take | `None`, the input of the service |
| `cameras` | the cameras that the person sees, in that order | none |
| `headset_camera` | the camera of `cameras` that the headset shows | the first one |
| `stereo_camera` | the camera of `cameras` that the headset shows in stereo, or `None` for no stereo (see [Cameras](#cameras)) | `None` |
| `jpeg_quality` | the JPEG quality of the camera images | 90 |
| `video_bitrate` | the bit rate of the camera images as H.264, in bits per second, or `None` for JPEG | `None` |
| `video_fps` | the frame rate that the H.264 encoder spreads `video_bitrate` over | 30 |
| `image_fps` | the most times a second that the client encodes the JPEG image of each camera, on a thread of its own, or `None` to encode the images in each frame request (see Frame requests with no images) | `None` |
| `hand_cutoff_hz` | the cutoff of a first-order low-pass filter on the pose of each controller that drives an arm, in Hz, or `None` for no filter. A cutoff `f` lags the hand by `1 / (2 pi f)` s: 32 ms at 5 Hz. The filter acts only while control of the arm is on | `None` |
| `tool_rotation` | in the wrist view of an arm, a turn of the hand turns its gripper about its own axes (see [Tool rotation](#tool-rotation)), or `None` for the `--tool_rotation` of the service | `None` |

`positronic.teleop.protocol.session_query` builds the query. In `positronic.cfg.policy`, `teleop_query` is the query
of `teleop` and `teleop_network`, and `teleop_collect_query`, `teleop_molmo_query` and `teleop_yam_query` are the
queries of `teleop_collect`, `teleop_molmo` and `teleop_yam`. All three set `operator_position` to `BACK`.
`teleop_yam_query` also sets `arms` to `BIMANUAL`. Set one parameter on the command line,
for example `--policy.address.query.headset_camera=image.wrist`. The episode records the values in
`inference.policy.server.effective_params`.

## Run the service on another machine

The service can run on the laptop of the person, and the run on a rig or a VM. Then the phone and the window need no
tunnel. The machine of the run must reach the laptop on port 5007, for example on a tailnet.

1. On the laptop, start the service on a host and a port, with a token:

   ```bash
   export AUTH_TOKEN=<a long random string>
   uv run positronic teleop --webxr=@positronic.cfg.webxr.iphone \
     --served_address=@positronic.teleop.command.network
   ```

2. On the machine of the run, set the same token and dial the laptop. The example uses touch controls.
   For pose tracking, omit the two timing flags.

   ```bash
   export AUTH_TOKEN=<the same string>
   uv run positronic eval run \
     --eval=@positronic.cfg.eval.sim.positronic.stack_cubes_collect \
     --policy=@positronic.cfg.policy.teleop_network --policy.address.host=<laptop> \
     --policy.address.query=@positronic.cfg.policy.teleop_collect_query \
     --inference_charge=none --max_real_time_factor=1 \
     --output_dir=~/datasets/stack_cubes_demos
   ```

- A session with no token or a wrong one gets HTTP 403.
- With `AUTH_TOKEN` unset, the service serves open: each peer that reaches the port can open a session. Then dial it
  with `--policy.headers=None`.
- The sessions have no TLS. Use a private network, such as a tailnet.
- A plan file sends the token with `auth_token_file` on the endpoint. See the plan-file section of
  [client/README.md](../../client/README.md). The `websocket`, `grpc` and `roboarena` wires have no TLS, so the token
  travels in clear on them. Keep the service on a private network, such as a tailnet, or put it behind a TLS wire.
- Each frame waits for one round trip of the network.
- `--served_address.port` changes the port. Give `--policy.address.port` the same value.
- On the Unix socket, the service takes no token, and `AUTH_TOKEN` has no effect.

## What a trial records

| Static | Value |
|---|---|
| `inference.policy.type` | `remote` |
| `inference.policy.server.type` | `teleop` |
| `inference.policy.server.effective_params.*` | the session parameters, for example `operator_position` |
| `inference.policy.action_fps` | Maximum requests per second, 100 for JPEG or `video_fps` for H.264 |
| `eval.ended_by` | `policy`, when Complete or Give up ended the trial |
| `eval.policy_end` | `complete` or `give_up` |
| `eval.terminated` | `False`, when the time limit ended the trial |
| `molmo.task_horizon_override` | the horizon of `--eval.horizon_sec`, in MolmoSpaces |

For training, use the episodes with `eval.policy_end = complete`.

Each arm's command signals start when teleop first drives that arm. In ordinary teleop an arm with its
clutch off receives no target. A pause keeps sending a fixed target. The client records `policy.log.hold`
(`policy.log.manager.hold` in DAgger) as a lossless boolean on each reply. A true value excludes the step
and all steps reusing that reply from corrections, until the next false value.

## View the recordings

```bash
uv run positronic-dataset-viewer --dataset.path=~/datasets/stack_cubes_demos
```

Record a few trial episodes first, and view them. One task needs 50 or more demonstrations. Keep the episodes short,
and vary how you come to the object.

## Limits

- A Cancel while the trial waits for Ready ends the whole `eval run`. The end of the ready limit does the same. To skip
  a trial, tap Ready, and then hold **Give up**: the episode records a Give up. When no controller data came in
  the wait, the error of the ready limit says so.
- In phone pose tracking, watch the window on the laptop. Touch controls show the selected camera on the phone.
- MolmoSpaces runs slowly and with jerks on a Mac, and the person feels it.
- Touch waits for each reply. In simulation it requires `--inference_charge=none` to pause the clock during each call.
  Use `--max_real_time_factor=1` to keep the simulation at or below real time. Pose tracking uses the default charge.
- The service waits for Ready while it prepares the session, before the episode starts. So the wait is outside the
  recording and the time limit. The wait blocks the control loop of the World. The service ends the wait after 120 s.
  A Ctrl-C during the wait closes the session, and the service stops the wait.
- The service serves one session at a time, and refuses a second one. Each trial opens a new session.
- The scripted headset sends only the right controller, so it does the trials of one-arm sessions only.
- A dropped touch session always ends the trial. The next trial needs a new Ready.
  In ordinary pose tracking, a session that drops between the first two frame requests can resume within 45 s.
  A session that ends before its first frame request ends its trial at once.
- Each frame request carries the camera images, so the images go at the rate of the frames, about the rate of the
  headset. A slow network can feel it.
- When the service is down, a trial fails after the connect deadline of the client (900 s).
- With no `XDG_RUNTIME_DIR`, the socket is in `positronic-<uid>` under the temporary directory. The service makes that
  directory private to the user.

## Check on a rig

Do this check once on each rig before its first human trial.

1. Start `positronic teleop` and a run with `--policy=@positronic.cfg.policy.teleop` on the rig.
2. Press Ready, and do not turn control on.
3. Watch the arm and the gripper for 10 s. Neither may move.
4. Turn control on, and move your hand slowly. The arm must follow from where it is, with no jump.
5. Check the recording. The first `robot_command` and `target_grip` samples should come when control turned on.

If the arm moves in step 3, stop the run, and report it before any human trial on that rig.

On a bimanual rig, use `--policy=@positronic.cfg.policy.teleop_yam`, and do steps 3 to 5 for each arm. The signals are
`robot_command.left`, `target_grip.left`, `robot_command.right` and `target_grip.right`.

## See Also

- [Data Collection](../../docs/data-collection.md) – headset setup, hardware setup and review of the data
- [Inference Guide](../../docs/inference.md) – the eval run and the station console
