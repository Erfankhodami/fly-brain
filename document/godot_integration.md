# Connect your Godot fly to the Python brain

Godot sends sensor readings over WebSocket. The Python server advances the brain by 16.6 ms per message and returns movement and feeding commands. The first playable prototype uses Godot 4 and GDScript.

## Start the server

Run this command from the `fly-brain` repo root in your `brain-fly` environment.

```bash
# 1. Activate the brain-fly conda environment
conda activate brain-fly

# 2. Run the Game server
python game_backend/game_server.py --device cuda --port 8080
```

Open `http://127.0.0.1:8080/health` from the machine running Godot. Once it responds, start your Godot scene. The game's visual dashboard is served by this same process. [Python server](../game_backend/game_server.py)

## Phase 1 · Playable cube prototype

Import `Godot_project/fly's-brain/project.godot` from this repository into Godot and press **F5** to run `node_3d.tscn`. The blue cube is the fly, the cream cube is sugar, and the purple cube is bitter. The HUD shows connection status, eye readings, taste contact, firing rates, thrust, turn, feeding, and escape.

| Control | Action |
| --- | --- |
| **Tab** | Switch the selected cube between sugar and bitter. The HUD shows the selection. |
| **WASD** or **arrow keys** | Move the selected cube while the fly runs. |
| **1** | Place the fly in contact with sugar. |
| **2** | Place the fly in contact with bitter. |
| **R** | Return the fly to its starting pose. |

When using the embedded Game view, select **Input** in its toolbar and click inside the game to give it keyboard focus. Each cube's taste area moves with its mesh. [Godot game input modes](https://docs.godotengine.org/en/4.7/tutorials/editor/game_embedding.html#interaction-mode)

### How the prototype is wired

- `fly.gd` calculates left and right eye intensity from the nearest food cube in view and reads each food's `Area3D` overlap. It applies the returned thrust and yaw to the fly and uses proboscis extension to show feeding.
- `fly_server.gd` runs the fly's `BrainLink`. It connects to `ws://127.0.0.1:8080/game_ws`, waits for the handshake, and keeps one sensor message in flight at a time. The HUD reads replies from this same connection.
- `sugar_cube.gd` handles keyboard selection and movement for both food cubes. Both can also be repositioned in the running scene using the editor's **Remote** tree and their X/Z positions.

### What we verified

- The live CUDA server returned motor frames that moved the fly. Sugar contact triggered MN9 activity and feeding.
- Bitter contact registered and feeding stopped. The brain emitted no escape command in that test.
- A Godot input test confirmed that the sugar cube moves on both axes, stops when the key is released, and still registers taste contact after moving.

## Phase 2 · Watch the fly's live brain

Start the game server above, press **F5** in Godot, and open the [Godot Fly Brain dashboard](http://127.0.0.1:8080/). The status changes from **Waiting for Godot** to **Live from Godot** as sensor messages arrive. Compare **Game Frame** in the browser with the frame counter in the Godot HUD to identify the same tick.

### How the dashboard works

- Godot sends its sensors to `/game_ws`. The game server advances the brain by one 16.6 ms tick and replies with a `motor_frame`. It sends the same frame, its sensor inputs, and the neurons that fired during that tick to browser observers on `/ws`.
- The browser shows a map of active neurons, a rolling two-second spike raster, eye readings, taste contact, firing rates, and the returned movement and feeding commands. Each raster column summarizes a game tick.
- The browser is read-only. Godot drives the simulation clock, so pausing or closing the Godot scene stops new ticks. For manual stimulation, run the standalone visual simulator on another port. [Game server](../game_backend/game_server.py) · [Standalone simulator](visual_simulation.md)

### Test and troubleshoot

- Press **1** in Godot to test sugar contact. Look for sugar receptor activity and watch the MN9 feeding rate. Press **2** to view the bitter contact input and receptor activity.
- If the page stays on **Waiting for Godot**, check that the Godot HUD says **Live** and that its `BrainLink` URL uses the same host and port as the browser. If the page shows **Stimulation Deck**, it is the standalone simulator. The game server also responds at `/health`.

### What we verified

- The Godot scene and dashboard received identical motor data on a CUDA tick with sugar receptor spikes and active feeding.
- Chrome displayed the live frame and sugar contact, then returned to **Waiting for Godot** after the game disconnected. An observer message left the simulation clock unchanged. The standalone dashboard also loaded on a separate port.

## Starter example for another scene

### Add a `BrainLink` node under your fly

Attach this script to a plain `Node` named `BrainLink`. The sample sends a fixed sugar-contact reading so you can test the connection before wiring your sensors.

```gdscript
extends Node

@export var brain_url := "ws://127.0.0.1:8080/game_ws"

var motor_frame: Dictionary = {}
var socket := WebSocketPeer.new()
var waiting_for_reply := false

func _ready() -> void:
    var error := socket.connect_to_url(brain_url)
    if error != OK:
        push_error("Brain connection failed: %s" % error)

func _physics_process(_delta: float) -> void:
    socket.poll()
    if socket.get_ready_state() != WebSocketPeer.STATE_OPEN:
        motor_frame.clear()
        return

    while socket.get_available_packet_count() > 0:
        var message: Variant = JSON.parse_string(socket.get_packet().get_string_from_utf8())
        if message is Dictionary and message.get("type") == "motor_frame":
            if motor_frame.is_empty():
                print("Received first brain motor frame")
            motor_frame = message
            waiting_for_reply = false

    if not waiting_for_reply:
        waiting_for_reply = socket.send_text(JSON.stringify(read_sensors())) == OK

func read_sensors() -> Dictionary:
    return {
        "vision": {"target_visible": false, "left_eye_intensity": 0.0, "right_eye_intensity": 0.0},
        "contact_taste": {"touching_sugar": true, "touching_bitter": false},
    }
```

The server sends a `handshake` first. The script waits for each `motor_frame` before sending another reading. [Godot WebSocketPeer](https://docs.godotengine.org/en/stable/classes/class_websocketpeer.html)

### Wire your fly's sensors and movement

- In `read_sensors()`, replace the fixed values with your fly's readings. Use visibility and left/right eye intensities from `0.0` to `1.0`, and set the taste flags from overlaps with sugar and bitter objects. [Python sensory encoder](../game_backend/sensory_encoder.py)
- In your existing fly controller's `_physics_process()`, start with `var frame: Dictionary = $BrainLink.motor_frame`. Once it contains a reply, scale `frame["locomotion"]["forward_thrust"]` by your walk speed and `frame["locomotion"]["yaw_torque"]` by your turn speed. Use `frame["feeding"]["proboscis_extension"]` to drive the feeding animation. Use zero brain-driven movement while the frame is empty. [Python motor decoder](../game_backend/motor_decoder.py) · [Godot CharacterBody3D](https://docs.godotengine.org/en/stable/classes/class_characterbody3d.html)
- Test with one sugar object. First look for `Received first brain motor frame` in Godot's Output. Then move the fly into contact and watch `frame["feeding"]["is_eating"]`. When it becomes `true`, the server returns zero forward thrust and yaw.
