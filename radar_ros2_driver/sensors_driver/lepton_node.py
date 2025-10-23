#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_srvs.srv import Trigger, SetBool
from sensor_msgs.msg import Image
from builtin_interfaces.msg import Time

import numpy as np
import cv2

from helpers.thermal_camera_init import ThermalCamera
from helpers.uvctypes import *
class ThermalCamNode(Node):
    def __init__(self):
        super().__init__('thermal_cam_node')
        self.pub_raw16  = self.create_publisher(Image, 'thermal/raw_data', 10)
        self.cam = ThermalCamera()

        try:
            if hasattr(self.cam, "set_pixel_format"):
                self.cam.set_pixel_format(b"Y16 ")
                self.get_logger().info("Requested camera pixel format: Y16")
        except Exception as e:
            self.get_logger().warn(f"set_pixel_format(Y16) not supported or failed: {e}")

        self.get_logger().info('ThermalCamera initialized.')

        self.timer = self.create_timer(0.1, self.loop_once)

    def now_time(self) -> Time:
        return self.get_clock().now().to_msg()

    def loop_once(self):

        try:
            frame_iter = self.cam_source_iter
        except AttributeError:
            self.cam_source_iter = iter(self.cam.read_thermal_data())
            frame_iter = self.cam_source_iter

        try:
            thermal_frame = next(frame_iter)  # numpy array, HxW (uint16或float)
        except StopIteration:
            self.cam_source_iter = iter(self.cam.read_thermal_data())
            return
        except Exception as e:
            self.get_logger().error(f'Error reading thermal frame: {e}')
            return

        thermal_frame = np.array(thermal_frame)
        if thermal_frame.dtype != np.uint16:
            tf = thermal_frame.astype(np.float32)   
            tf_min, tf_max = float(np.min(tf)), float(np.max(tf))
            if tf_max > tf_min:
                tf_scaled = (tf - tf_min) * (65535.0 / (tf_max - tf_min))
            else:
                tf_scaled = np.zeros_like(tf, dtype=np.float32)
            raw16 = tf_scaled.astype(np.uint16)
        else:
            raw16 = thermal_frame

        msg_raw = Image()
        msg_raw.header.stamp = self.now_time()
        msg_raw.header.frame_id = 'thermal_frame'
        msg_raw.height, msg_raw.width = raw16.shape[:2]
        msg_raw.encoding = 'mono16'
        msg_raw.is_bigendian = 0
        msg_raw.step = msg_raw.width * 2
        msg_raw.data = raw16.tobytes()
        self.pub_raw16.publish(msg_raw)

def main():
    rclpy.init()
    node = ThermalCamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
