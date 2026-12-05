// A short buzz of a controller, at the start of a contact of the arm that it drives
const BUZZ_INTENSITY = 0.8;
const BUZZ_MS = 80;
// The field of a message on `/ws` to the page that names the hands whose controllers buzz (`positronic.drivers.webxr`)
const BUZZ = 'buzz';

// Buzz each controller of `session` whose hand the `buzz` field of `message` names. A message with no `buzz` field and
// a controller with no haptic actuator do nothing
export function buzz(session, message) {
  const hands = message[BUZZ] ?? [];
  for (const inputSource of session.inputSources) {
    if (!hands.includes(inputSource.handedness) || !inputSource.gamepad) continue;
    const gamepad = inputSource.gamepad;
    const actuator = gamepad.hapticActuators?.[0];
    if (actuator?.pulse) {
      actuator.pulse(BUZZ_INTENSITY, BUZZ_MS);
    } else if (gamepad.vibrationActuator?.playEffect) {
      gamepad.vibrationActuator.playEffect('dual-rumble', {
        duration: BUZZ_MS, strongMagnitude: BUZZ_INTENSITY, weakMagnitude: BUZZ_INTENSITY,
      });
    }
  }
}
