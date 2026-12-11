// A light pulse of a controller whose arm is near a limit, at each read of the page state while the arm stays there
const PULSE_INTENSITY = 0.4;
const PULSE_MS = 50;

// Pulse each controller of `session` whose hand is in `hands`. A controller with no haptic actuator does nothing
export function pulseHands(session, hands) {
  for (const inputSource of session.inputSources) {
    if (!hands.includes(inputSource.handedness) || !inputSource.gamepad) continue;
    const gamepad = inputSource.gamepad;
    const actuator = gamepad.hapticActuators?.[0];
    if (actuator?.pulse) {
      actuator.pulse(PULSE_INTENSITY, PULSE_MS);
    } else if (gamepad.vibrationActuator?.playEffect) {
      gamepad.vibrationActuator.playEffect('dual-rumble', {
        duration: PULSE_MS, strongMagnitude: PULSE_INTENSITY, weakMagnitude: PULSE_INTENSITY,
      });
    }
  }
}
