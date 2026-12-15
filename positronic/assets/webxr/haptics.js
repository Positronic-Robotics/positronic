// A short buzz of a controller, at the start of a contact of the arm that it drives
const CONTACT_BUZZ = { intensity: 0.8, ms: 80 };
// A light pulse of a controller whose arm is near a limit
const LIMIT_PULSE = { intensity: 0.4, ms: 50 };
// The field of a message on `/ws` to the page that names the hands whose controllers buzz (`positronic.drivers.webxr`)
const BUZZ = 'buzz';

// Vibrate each controller of `session` whose hand is in `hands`. A controller with no haptic actuator does nothing
function vibrate(session, hands, { intensity, ms }) {
  for (const inputSource of session.inputSources) {
    if (!hands.includes(inputSource.handedness) || !inputSource.gamepad) continue;
    const gamepad = inputSource.gamepad;
    const actuator = gamepad.hapticActuators?.[0];
    if (actuator?.pulse) {
      actuator.pulse(intensity, ms);
    } else if (gamepad.vibrationActuator?.playEffect) {
      gamepad.vibrationActuator.playEffect('dual-rumble', {
        duration: ms, strongMagnitude: intensity, weakMagnitude: intensity,
      });
    }
  }
}

// Buzz each controller of `session` whose hand the `buzz` field of `message` names. A message with no `buzz` field
// buzzes no controller
export function buzz(session, message) {
  vibrate(session, message[BUZZ] ?? [], CONTACT_BUZZ);
}

// Pulse each controller of `session` whose hand is in `hands`
export function pulseHands(session, hands) {
  vibrate(session, hands, LIMIT_PULSE);
}
