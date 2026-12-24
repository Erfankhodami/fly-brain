extends Node

const RETRY_DELAY_MS := 1000
const REPLY_TIMEOUT_MS := 2500

@export var brain_url := "ws://127.0.0.1:8080/game_ws"

var motor_frame: Dictionary = {}
var status := "Connecting"
var _socket := WebSocketPeer.new()
var _retry_at_ms := 0
var _reply_due_ms := 0
var _received_handshake := false

func exchange(sensors: Dictionary) -> void:
	var now := Time.get_ticks_msec()
	_socket.poll()

	if _socket.get_ready_state() == WebSocketPeer.STATE_CLOSED:
		motor_frame.clear()
		_reply_due_ms = 0
		_received_handshake = false
		status = "Waiting for Python server"
		if now >= _retry_at_ms:
			_socket = WebSocketPeer.new()
			_retry_at_ms = now + RETRY_DELAY_MS
			if _socket.connect_to_url(brain_url) == OK:
				status = "Connecting"
		return

	if _socket.get_ready_state() != WebSocketPeer.STATE_OPEN:
		return

	while _socket.get_available_packet_count() > 0:
		var message: Variant = JSON.parse_string(_socket.get_packet().get_string_from_utf8())
		if message is Dictionary:
			match message.get("type"):
				"handshake":
					_received_handshake = true
				"motor_frame":
					motor_frame = message
					_reply_due_ms = 0
					status = "Live"

	if _reply_due_ms != 0:
		if now >= _reply_due_ms:
			motor_frame.clear()
			status = "Brain reply timed out"
			_socket.close()
		return

	if _received_handshake and _socket.send_text(JSON.stringify(sensors)) == OK:
		_reply_due_ms = now + REPLY_TIMEOUT_MS
