/**
 * WebXR Video Player class that displays a video stream on a plane in AR
 */

import { WebRTCVideo } from './webrtc-video.js';

// How the plane shows the video: as it is, as it is for a view with no task, with black clear so that only bright parts
// float over the room, or not at all
export const PANEL_MODE = { ON_BLACK: 'on_black', NO_TASK: 'no_task', CLEAR_BLACK: 'clear_black', HIDDEN: 'hidden' };
const PANEL_CYCLE = [PANEL_MODE.ON_BLACK, PANEL_MODE.NO_TASK, PANEL_MODE.CLEAR_BLACK, PANEL_MODE.HIDDEN];
// The height of the plane in meters, 2 m in front of the eyes. The view with the column of the other cameras is wider
const PANEL_HEIGHT_M = 0.85;

// The age of the video from which the age line is amber, and from which it is red and says VIDEO STALE
const AGE_WARN_MS = 300;
const AGE_STALE_MS = 500;
const AGE_COLOUR = { fresh: '#ffffff', warn: '#ffd166', stale: '#ff4d4d', unknown: '#b0b0b0' };
// The height of the age line in meters, the size of its canvas in pixels, and how often it draws its text again
const AGE_HEIGHT_M = 0.06;
const AGE_CANVAS = { width: 512, height: 64 };
const AGE_REDRAW_MS = 100;

// The text and the colour of the age line for an age of `WebRTCVideo.videoAge`
export function ageText(age) {
  if (age === null) return { text: 'Video: no frame yet', colour: AGE_COLOUR.unknown };
  if (age.ageMs === null) {
    if (age.shownMs < AGE_STALE_MS) return { text: 'Video age unknown', colour: AGE_COLOUR.unknown };
    return { text: `VIDEO STALE: no frame for ${(age.shownMs / 1000).toFixed(1)} s`, colour: AGE_COLOUR.stale };
  }
  if (age.ageMs >= AGE_STALE_MS) {
    return { text: `VIDEO STALE ${(age.ageMs / 1000).toFixed(1)} s`, colour: AGE_COLOUR.stale };
  }
  const colour = age.ageMs >= AGE_WARN_MS ? AGE_COLOUR.warn : AGE_COLOUR.fresh;
  return { text: `Video ${Math.round(age.ageMs)} ms`, colour };
}

// The age of the video on a line above the top right corner of the plane
class AgeLine {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = AGE_CANVAS.width;
    this.canvas.height = AGE_CANVAS.height;
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.material = new THREE.MeshBasicMaterial({ map: this.texture, transparent: true });
    this.width = AGE_HEIGHT_M * AGE_CANVAS.width / AGE_CANVAS.height;
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(this.width, AGE_HEIGHT_M), this.material);
    this.text = null;
    this.drawnAt = -Infinity;
  }

  // Put the line above the top right corner of a plane `planeWidth` meters wide
  place(planeWidth) {
    this.mesh.position.set((planeWidth - this.width) / 2, (PANEL_HEIGHT_M + AGE_HEIGHT_M) / 2 + 0.01, 0);
  }

  show(age, now) {
    if (now - this.drawnAt < AGE_REDRAW_MS) return;
    this.drawnAt = now;
    const { text, colour } = ageText(age);
    if (text === this.text) return;
    this.text = text;
    const context = this.canvas.getContext('2d');
    context.clearRect(0, 0, AGE_CANVAS.width, AGE_CANVAS.height);
    context.font = `bold ${AGE_CANVAS.height * 0.6}px system-ui, sans-serif`;
    const textWidth = context.measureText(text).width;
    const pad = AGE_CANVAS.height * 0.2;
    context.fillStyle = 'rgba(0, 0, 0, 0.6)';
    context.fillRect(AGE_CANVAS.width - textWidth - 2 * pad, 0, textWidth + 2 * pad, AGE_CANVAS.height);
    context.fillStyle = colour;
    context.textAlign = 'right';
    context.textBaseline = 'middle';
    context.fillText(text, AGE_CANVAS.width - pad, AGE_CANVAS.height / 2);
    this.texture.needsUpdate = true;
  }

  dispose() {
    this.texture.dispose();
    this.material.dispose();
    this.mesh.geometry.dispose();
  }
}

export class WebXRVideoPlayer {
    constructor() {
        this.videoTexture = null;
        this.videoMaterial = null;
        this.videoPlane = null;
        this.videoGroup = null;
        this.ageLine = null;
        this.video = null;
        this.rtc = null;
        this.scene = null;
        this.camera = null;
    }

    // `signaling` carries the WebRTC setup messages of the video (`SocketSignaling` of core.js)
    async init(scene, camera, signaling) {
        console.log("Initializing WebXRVideoPlayer");
        this.scene = scene;
        this.camera = camera;

        // The WebRTC track plays in this element, and the plane shows it
        this.video = document.createElement('video');
        this.video.muted = true;
        this.video.playsInline = true;
        this.videoTexture = new THREE.VideoTexture(this.video);
        this.videoMaterial = new THREE.ShaderMaterial({
            uniforms: {
                map: { value: this.videoTexture },
                blueBoost: { value: 1.0 },
                contrast: { value: 1.0 },  // 1.0 is normal, >1.0 increases contrast
                // 1.0 shows black as clear: text on black floats over the room
                clearBlack: { value: 0.0 }
            },
            vertexShader: `
                varying vec2 vUv;
                void main() {
                    vUv = uv;
                    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                }
            `,
            fragmentShader: `
                uniform sampler2D map;
                uniform float blueBoost;
                uniform float contrast;
                uniform float clearBlack;
                varying vec2 vUv;
                void main() {
                    vec4 texColor = texture2D(map, vUv);
                    // Apply contrast adjustment
                    texColor.rgb = (texColor.rgb - 0.5) * contrast + 0.5;
                    // Boost blue channel
                    texColor.b = min(1.0, texColor.b * blueBoost);
                    // Clamp final colors to valid range
                    texColor.rgb = clamp(texColor.rgb, 0.0, 1.0);
                    float brightest = max(texColor.r, max(texColor.g, texColor.b));
                    if (clearBlack > 0.5 && brightest < 0.15) {
                        texColor.a = 0.0;
                    }
                    gl_FragColor = texColor;
                }
            `,
            side: THREE.DoubleSide,
            transparent: true,
        });

        // A plane of a fixed height, whose width follows the aspect of the video (see fitPlane)
        this.videoPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.videoMaterial);
        this.videoPlane.scale.set(PANEL_HEIGHT_M * 4 / 3, PANEL_HEIGHT_M, 1);

        // Create a group to hold the video plane
        this.videoGroup = new THREE.Group();
        this.videoGroup.add(this.videoPlane);
        this.ageLine = new AgeLine();
        this.ageLine.place(this.videoPlane.scale.x);
        this.videoGroup.add(this.ageLine.mesh);
        this.scene.add(this.videoGroup);
        this.mode = PANEL_MODE.ON_BLACK;
        this.applyMode();

        this.video.addEventListener('resize', () => this.fitPlane());
        this.rtc = new WebRTCVideo(signaling, this.video);
    }

    fitPlane() {
        if (this.video.videoHeight === 0) return;
        this.videoPlane.scale.x = PANEL_HEIGHT_M * this.video.videoWidth / this.video.videoHeight;
        this.ageLine.place(this.videoPlane.scale.x);
    }

    update() {
        if (!this.videoGroup || !this.camera || !this.videoGroup.visible) return;

        // Get camera position and orientation
        const cameraPosition = new THREE.Vector3();
        const cameraQuaternion = new THREE.Quaternion();
        this.camera.getWorldPosition(cameraPosition);
        this.camera.getWorldQuaternion(cameraQuaternion);

        // Position the video plane 2 meters in front of the camera
        const offset = new THREE.Vector3(0, 0, -2);
        offset.applyQuaternion(cameraQuaternion);

        // Update video plane position and orientation
        this.videoGroup.position.copy(cameraPosition).add(offset);
        this.videoGroup.quaternion.copy(cameraQuaternion);
        const now = performance.now();
        this.ageLine.show(this.rtc.videoAge(now), now);
    }

    // The age in ms of the video for the service: from the camera, or from the show of the newest frame while the page
    // does not know the age from the camera. Null before the first frame, and undefined while the panel is hidden, as
    // the teleoperator then sees the room and not the video
    videoAgeMs(now = performance.now()) {
        if (this.mode === PANEL_MODE.HIDDEN) return undefined;
        const age = this.rtc.videoAge(now);
        return age === null ? null : age.ageMs ?? age.shownMs;
    }

    applyMode() {
        if (!this.videoGroup) return;
        this.videoGroup.visible = this.mode !== PANEL_MODE.HIDDEN;
        this.videoMaterial.uniforms.clearBlack.value = this.mode === PANEL_MODE.CLEAR_BLACK ? 1.0 : 0.0;
    }

    // The next mode in PANEL_CYCLE: on black, on black with no task, with black clear, hidden, and on black again.
    // Returns the new mode
    cycleMode() {
        this.mode = PANEL_CYCLE[(PANEL_CYCLE.indexOf(this.mode) + 1) % PANEL_CYCLE.length];
        this.applyMode();
        return this.mode;
    }

    show() {
        if (this.videoGroup) {
            console.log("Showing video plane");
            this.videoGroup.visible = true;
        }
    }

    hide() {
        if (this.videoGroup) {
            console.log("Hiding video plane");
            this.videoGroup.visible = false;
        }
    }

    dispose() {
        if (this.rtc) {
            this.rtc.close();
        }
        if (this.videoTexture) {
            this.videoTexture.dispose();
        }
        if (this.videoMaterial) {
            this.videoMaterial.dispose();
        }
        if (this.videoPlane) {
            this.videoPlane.geometry.dispose();
        }
        if (this.ageLine) {
            this.ageLine.dispose();
        }
        if (this.videoGroup && this.scene) {
            this.scene.remove(this.videoGroup);
        }
    }
}
