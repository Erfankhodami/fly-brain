extends CharacterBody3D

@export var sugar_cube: Area3D
@export var bitter_cube: Area3D
@export var telemetry_label: Label
@export var walk_speed := 2.2
@export var turn_speed := 2.6
@export var escape_speed := 1.1
@export var sight_range := 7.0

@onready var brain = $BrainLink
@onready var proboscis: MeshInstance3D = $Proboscis
@onready var start_pose := global_transform

var _placement_requested := false
var _test_cube: Area3D

func _physics_process(delta: float) -> void:
	if _placement_requested:
		_place_fly()
		_placement_requested = false
		return # Let physics refresh the overlaps before sending the next reading.

	var sensors := _read_sensors()
	brain.exchange(sensors)

	var frame: Dictionary = brain.motor_frame
	var locomotion: Dictionary = frame.get("locomotion", {})
	var feeding: Dictionary = frame.get("feeding", {})
	var thrust := float(locomotion.get("forward_thrust", 0.0))
	var yaw := float(locomotion.get("yaw_torque", 0.0))
	var eating := bool(feeding.get("is_eating", false))
	var escaping := bool(locomotion.get("is_escaping", false))
	var extension := float(feeding.get("proboscis_extension", 0.0))

	rotate_y(-yaw * turn_speed * delta)
	var speed := thrust * walk_speed
	if escaping and not eating:
		speed = -escape_speed
	velocity = -global_transform.basis.z * speed
	move_and_slide()
	position.x = clampf(position.x, -5.0, 5.0)
	position.z = clampf(position.z, -5.0, 5.0)

	proboscis.visible = extension > 0.02
	proboscis.position.z = -0.5 - extension * 0.22
	proboscis.scale.z = maxf(extension, 0.01)
	_update_telemetry(sensors, frame, thrust, yaw, eating, escaping)

func _read_sensors() -> Dictionary:
	var closest := sight_range
	var azimuth := 0.0
	for food: Area3D in [sugar_cube, bitter_cube]:
		var relative := to_local(food.global_position)
		var distance := Vector2(relative.x, relative.z).length()
		var angle := rad_to_deg(atan2(relative.x, -relative.z))
		if distance < closest and absf(angle) < 100.0:
			closest = distance
			azimuth = angle

	var visible_target := closest < sight_range
	var strength := 1.0 - 0.65 * closest / sight_range if visible_target else 0.0
	return {
		"vision": {
			"target_visible": visible_target,
			"left_eye_intensity": strength * maxf(0.0, 1.0 - absf(azimuth + 35.0) / 90.0),
			"right_eye_intensity": strength * maxf(0.0, 1.0 - absf(azimuth - 35.0) / 90.0),
			"target_azimuth_deg": azimuth,
			"target_distance": closest if visible_target else 0.0,
		},
		"contact_taste": {
			"touching_sugar": sugar_cube.overlaps_body(self),
			"touching_bitter": bitter_cube.overlaps_body(self),
		},
	}

func _update_telemetry(sensors: Dictionary, frame: Dictionary, thrust: float, yaw: float,
		eating: bool, escaping: bool) -> void:
	var taste: Dictionary = sensors["contact_taste"]
	var eyes: Dictionary = sensors["vision"]
	var rates: Dictionary = frame.get("telemetry", {})
	var feeding: Dictionary = frame.get("feeding", {})
	var lines := PackedStringArray([
		"Brain: %s  |  frame %d  |  %.1f ms" % [
			brain.status, frame.get("frame_idx", 0), frame.get("compute_ms", 0.0)],
		"Eyes L %.2f / R %.2f  |  Sugar %s  |  Bitter %s" % [
			eyes["left_eye_intensity"], eyes["right_eye_intensity"],
			"yes" if taste["touching_sugar"] else "no",
			"yes" if taste["touching_bitter"] else "no"],
	])
	if not frame.is_empty():
		lines.append("Walk %.1f Hz  |  Steer L %.1f / R %.1f Hz  |  MN9 %.1f Hz" % [
			rates.get("p9_odn1_hz", 0.0), rates.get("dna02_left_hz", 0.0),
			rates.get("dna02_right_hz", 0.0), feeding.get("mn9_rate_hz", 0.0)])
		lines.append("Thrust %.2f  |  Yaw %+.2f  |  Eating %s  |  Escape %s" % [
			thrust, yaw, "yes" if eating else "no", "yes" if escaping else "no"])
	telemetry_label.text = "\n".join(lines)

func _unhandled_key_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.physical_keycode:
			KEY_1:
				_test_cube = sugar_cube
			KEY_2:
				_test_cube = bitter_cube
			KEY_R:
				_test_cube = null
			_:
				return
		_placement_requested = true
		get_viewport().set_input_as_handled()

func _place_fly() -> void:
	global_transform = start_pose
	if _test_cube != null:
		var food_position := _test_cube.global_position
		global_position = Vector3(food_position.x, start_pose.origin.y, food_position.z + 0.88)
	velocity = Vector3.ZERO
	reset_physics_interpolation()
