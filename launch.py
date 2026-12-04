#!/usr/bin/env python3
"""ROS2 robot visualization entry point (ros2-viser).

The browser page is opened as early as possible: only ``viser`` + the light
network helper are imported, the server is created, and the URL is printed
before the heavy visualization dependencies (yourdfpy / rclpy / interface) are
imported. The visualizer then attaches to the already-running server.
"""

import argparse
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] [%(asctime)s] [%(name)s]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ros2-viser launcher")
    parser.add_argument(
        "--collision-meshes",
        action="store_true",
        help="load collision meshes at startup (slower; the GUI loads them on demand otherwise)",
    )
    parser.add_argument(
        "--robot-timeout",
        type=float,
        default=0.0,
        help="seconds to wait for /robot_description (0 = forever)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # ------------------------------------------------------------------
    # 1) Serve the page first: light imports + ViserServer only.
    # ------------------------------------------------------------------
    import viser

    from ros2_viser.network_utils import (
        display_server_info,
        get_local_ip,
        get_viser_server_port,
    )

    server = viser.ViserServer()
    try:
        server_port = get_viser_server_port(server)
        local_ip, interface_name, is_wifi = get_local_ip()
        display_server_info(
            f"http://{local_ip}:{server_port}",
            local_ip,
            interface_name,
            is_wifi,
            server_port,
        )
    except Exception as exc:  # pragma: no cover - display only
        logging.getLogger(__name__).warning("Unable to display server info: %s", exc)

    # ------------------------------------------------------------------
    # 2) Heavy imports + visualizer attach to the running server.
    # ------------------------------------------------------------------
    from ros2_viser import ROS2ViserConfig, ROS2ViserVisualizer

    config = ROS2ViserConfig(
        robot_description_topic="/robot_description",
        joint_states_topic="/joint_states",
        root_node_name="/robot",
        # Mobile bases (G1D): keep scene ≡ world so robot and OCS2 markers share height.
        visualization_frame="world",
        update_rate=100.0,
        robot_description_timeout=args.robot_timeout,
        load_collision_meshes=args.collision_meshes,
    )

    print("=" * 60)
    print("Starting ros2-viser. Opens an empty scene first; robots are detected")
    print("from */robot_description topics (auto-load when exactly one is found).")
    print("=" * 60)

    visualizer = ROS2ViserVisualizer(config, server=server)
    try:
        visualizer.start()
        print("\n✅ Visualizer started successfully!")
        print("Press Ctrl+C to stop.\n")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping visualizer...")
    except Exception as exc:
        print(f"\n❌ Error: {exc}")
        import traceback

        traceback.print_exc()
    finally:
        visualizer.stop()
        print("Visualizer stopped.")


if __name__ == "__main__":
    main()
