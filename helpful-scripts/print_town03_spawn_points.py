import carla

# Connect to the Carla server
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)

# Load Town03
world = client.load_world('Town03')

# Get all spawn points
spawn_points = world.get_map().get_spawn_points()

print(f"Found {len(spawn_points)} spawn points in Town03:")
for i, sp in enumerate(spawn_points):
    loc = sp.location
    rot = sp.rotation
    print(f"Spawn {i}: x={loc.x:.1f}, y={loc.y:.1f}, z={loc.z:.1f}, yaw={rot.yaw:.1f}, pitch={rot.pitch:.1f}, roll={rot.roll:.1f}")
