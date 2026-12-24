extends Area3D

const ARENA_LIMIT := 5.0

@export var move_speed := 3.0

func _physics_process(delta: float) -> void:
	var left := Input.is_physical_key_pressed(KEY_LEFT) or Input.is_physical_key_pressed(KEY_A)
	var right := Input.is_physical_key_pressed(KEY_RIGHT) or Input.is_physical_key_pressed(KEY_D)
	var up := Input.is_physical_key_pressed(KEY_UP) or Input.is_physical_key_pressed(KEY_W)
	var down := Input.is_physical_key_pressed(KEY_DOWN) or Input.is_physical_key_pressed(KEY_S)
	var direction := Vector2(int(right) - int(left), int(down) - int(up))
	if direction.is_zero_approx():
		return

	var movement := direction.normalized() * move_speed * delta
	position.x = clampf(position.x + movement.x, -ARENA_LIMIT, ARENA_LIMIT)
	position.z = clampf(position.z + movement.y, -ARENA_LIMIT, ARENA_LIMIT)
