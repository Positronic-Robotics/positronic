/**
 * WebXR Video Player class that displays a video stream on a plane in AR
 */

import { WebRTCVideo } from './webrtc-video.js';

// How the plane shows the video: as it is, as it is for a view with no task, with black clear so that only bright parts
// float over the room, or not at all
export const PANEL_MODE = { ON_BLACK: 'on_black', NO_TASK: 'no_task', CLEAR_BLACK: 'clear_black', HIDDEN: 'hidden' };
const PANEL_CYCLE = [PANEL_MODE.ON_BLACK, PANEL_MODE.NO_TASK, PANEL_MODE.CLEAR_BLACK, PANEL_MODE.HIDDEN];
// The plane stands this far from the head, and its width spans this angle at the head
const PANEL_DISTANCE_M = 2;
const PANEL_WIDTH_DEG = 50;
// The notice over the plane: dark text on yellow, as the notices of the page. It stands in front of the plane
const NOTICE_WIDTH_M = 1.4;
const NOTICE_HEIGHT_M = 0.35;
const NOTICE_OFFSET_M = 0.01;
const NOTICE_PX_PER_M = 800;
const NOTICE_FONT_PX = 48;
const NOTICE_PADDING_PX = 40;

export class WebXRVideoPlayer {
    // The width and the height in meters of the plane for a video of `aspect` (width over height)
    static #panelSize(aspect) {
        const width = 2 * PANEL_DISTANCE_M * Math.tan(PANEL_WIDTH_DEG * Math.PI / 360);
        return { width, height: width / aspect };
    }

    // The place of the plane in front of `head` (an `XRRigidTransform`, or its `position` and `orientation`): on the line
    // of view of the head, turned to the head, with its top edge level
    static #panelInFront(head) {
        const { x, y, z, w } = head.orientation;
        // The third and the first column of the rotation matrix. The view looks along minus the third column
        const back = { x: 2 * (x * z + w * y), y: 2 * (y * z - w * x), z: 1 - 2 * (x * x + y * y) };
        const right = { x: 1 - 2 * (y * y + z * z), z: 2 * (x * z - w * y) };
        const level = Math.hypot(back.x, back.z);
        // A head that looks straight up or down has no horizontal direction of view: its right side gives the turn
        const yaw = level > 1e-6 ? Math.atan2(back.x, back.z) : Math.atan2(-right.z, right.x);
        const pitch = Math.atan2(-back.y, level);
        const [cy, sy, cp, sp] = [Math.cos(yaw / 2), Math.sin(yaw / 2), Math.cos(pitch / 2), Math.sin(pitch / 2)];
        return {
            position: {
                x: head.position.x - PANEL_DISTANCE_M * back.x,
                y: head.position.y - PANEL_DISTANCE_M * back.y,
                z: head.position.z - PANEL_DISTANCE_M * back.z,
            },
            // The turn by `yaw` about the vertical, after the turn by `pitch` about the horizontal
            orientation: { x: cy * sp, y: sy * cp, z: -sy * sp, w: cy * cp },
        };
    }

    constructor() {
        this.videoTexture = null;
        this.videoMaterial = null;
        this.videoPlane = null;
        this.videoGroup = null;
        // The notice over the plane and the text that it shows, or null for no notice
        this.notice = null;
        this.noticeText = null;
        this.video = null;
        this.rtc = null;
        this.scene = null;
        // Whether the plane has its place in the room. The next `update` places a plane with no place
        this.placed = false;
        // The reference space that the plane follows
        this.originSpace = null;
    }

    // `signaling` carries the WebRTC setup messages of the video (`SocketSignaling` of core.js), and the video connection
    // carries the controller messages of `controllerChannel` (`ControllerChannel` of core.js)
    async init(scene, signaling, controllerChannel) {
        console.log("Initializing WebXRVideoPlayer");
        this.scene = scene;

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

        // A plane of a fixed width, whose height follows the aspect of the video (see fitPlane)
        this.videoPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.videoMaterial);
        const { width, height } = WebXRVideoPlayer.#panelSize(4 / 3);
        this.videoPlane.scale.set(width, height, 1);

        // Create a group to hold the video plane
        this.videoGroup = new THREE.Group();
        this.videoGroup.add(this.videoPlane);
        this.scene.add(this.videoGroup);
        this.mode = PANEL_MODE.ON_BLACK;
        this.applyMode();

        this.video.addEventListener('resize', () => this.fitPlane());
        this.rtc = new WebRTCVideo(signaling, this.video, controllerChannel);
    }

    fitPlane() {
        if (this.video.videoHeight === 0) return;
        const { width, height } = WebXRVideoPlayer.#panelSize(this.video.videoWidth / this.video.videoHeight);
        this.videoPlane.scale.set(width, height, 1);
    }

    // Place the plane in front of the head at the next `update`
    recenter() {
        this.placed = false;
    }

    // `refSpace` is the reference space of this frame. A new space, and a reset of the space, which a recenter of the
    // headset makes, place the plane again
    followOrigin(refSpace) {
        if (refSpace === this.originSpace) return;
        this.originSpace = refSpace;
        refSpace.addEventListener('reset', () => this.recenter());
        this.recenter();
    }

    // `head` is the pose of the viewer in this frame. The plane keeps its place in the room until a recenter
    update(head) {
        if (!this.videoGroup || this.placed) return;
        const { position, orientation } = WebXRVideoPlayer.#panelInFront(head);
        this.videoGroup.position.set(position.x, position.y, position.z);
        this.videoGroup.quaternion.set(orientation.x, orientation.y, orientation.z, orientation.w);
        this.placed = true;
    }

    // Place the plane from the head in `frame`, in the reference space that three.js (`xr`, `renderer.xr`) draws in.
    // Until three.js presents a session, its space is null or the space of an earlier session
    placeInFrame(xr, frame) {
        if (!xr.isPresenting) return;
        const space = xr.getReferenceSpace();
        this.followOrigin(space);
        const head = frame.getViewerPose(space);
        if (head) this.update(head.transform);
    }

    // A hidden plane keeps its group, so the notice shows in each mode
    applyMode() {
        if (!this.videoGroup) return;
        this.videoPlane.visible = this.mode !== PANEL_MODE.HIDDEN;
        this.videoMaterial.uniforms.clearBlack.value = this.mode === PANEL_MODE.CLEAR_BLACK ? 1.0 : 0.0;
    }

    // Show `text` in a notice over the plane, or no notice for null
    showNotice(text) {
        if (!this.videoGroup || text === this.noticeText) return;
        this.noticeText = text;
        if (this.notice === null) {
            this.notice = WebXRVideoPlayer.#noticeMesh();
            this.notice.position.z = NOTICE_OFFSET_M;
            this.videoGroup.add(this.notice);
        }
        this.notice.visible = text !== null;
        if (text !== null) WebXRVideoPlayer.#drawNotice(this.notice.material.map, text);
    }

    static #noticeMesh() {
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(NOTICE_WIDTH_M * NOTICE_PX_PER_M);
        canvas.height = Math.round(NOTICE_HEIGHT_M * NOTICE_PX_PER_M);
        const material = new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(canvas) });
        return new THREE.Mesh(new THREE.PlaneGeometry(NOTICE_WIDTH_M, NOTICE_HEIGHT_M), material);
    }

    // Draw `text` on the canvas of `texture`, with a line break before each word that does not fit
    static #drawNotice(texture, text) {
        const canvas = texture.image;
        const context = canvas.getContext('2d');
        context.fillStyle = '#fff1c2';
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.font = `600 ${NOTICE_FONT_PX}px system-ui, sans-serif`;
        const lines = [];
        for (const word of text.trim().split(/\s+/)) {
            const line = lines.length ? `${lines.at(-1)} ${word}` : word;
            if (lines.length && context.measureText(line).width <= canvas.width - 2 * NOTICE_PADDING_PX) {
                lines[lines.length - 1] = line;
            } else {
                lines.push(word);
            }
        }
        const lineHeight = NOTICE_FONT_PX * 1.3;
        const top = (canvas.height - lines.length * lineHeight) / 2;
        context.fillStyle = '#5c3d00';
        context.textBaseline = 'middle';
        lines.forEach((line, index) => context.fillText(line, NOTICE_PADDING_PX, top + (index + 0.5) * lineHeight));
        texture.needsUpdate = true;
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
        if (this.videoGroup && this.scene) {
            this.scene.remove(this.videoGroup);
        }
    }
}
