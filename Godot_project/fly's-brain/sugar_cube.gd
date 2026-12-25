extends Area3D

const ARENA_LIMIT := 5.0

@export var move_speed := 3.0

@onready var bitter_cube: Area3D = $"../BitterCube"
@onready var controls_label: Label = $"../HUD/Readout/Controls"

var _selected_cube: Area3D
var _arena_bounds := Rect2(-ARENA_LIMIT, -ARENA_LIMIT, 2.0 * ARENA_LIMIT, 2.0 * ARENA_LIMIT)

func _ready() -> void:
	# Include food placed beyond the standard arena through the editor.
	for cube: Area3D in [self, bitter_cube]:
		_arena_bounds = _arena_bounds.expand(Vector2(cube.position.x, cube.position.z))
	_select_cube(self)

func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo and event.physical_keycode == KEY_TAB:
		_select_cube(bitter_cube if _selected_cube == self else self)
		get_viewport().set_input_as_handled()

func _physics_process(delta: float) -> void:
	var left := Input.is_physical_key_pressed(KEY_LEFT) or Input.is_physical_key_pressed(KEY_A)
	var right := Input.is_physical_key_pressed(KEY_RIGHT) or Input.is_physical_key_pressed(KEY_D)
	var up := Input.is_physical_key_pressed(KEY_UP) or Input.is_physical_key_pressed(KEY_W)
	var down := Input.is_physical_key_pressed(KEY_DOWN) or Input.is_physical_key_pressed(KEY_S)
	var direction := Vector2(int(right) - int(left), int(down) - int(up))
	if direction.is_zero_approx():
		return

	var movement := direction.normalized() * move_speed * delta
	_selected_cube.position.x = clampf(_selected_cube.position.x + movement.x,
			_arena_bounds.position.x, _arena_bounds.end.x)
	_selected_cube.position.z = clampf(_selected_cube.position.z + movement.y,
			_arena_bounds.position.y, _arena_bounds.end.y)

func _select_cube(cube: Area3D) -> void:
	_selected_cube = cube
	var food_name := "Sugar" if cube == self else "Bitter"
	controls_label.text = ("Click the game to focus\nSelected: %s   Tab  Switch cube   WASD / Arrows  Move\n"
			+ "1  Sugar contact    2  Bitter contact    R  Return to start") % food_name
