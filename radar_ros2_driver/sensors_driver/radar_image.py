#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
import numpy as np
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp
from helpers.DigitalBeamForming import DigitalBeamForming
from helpers.DopplerAlgo import DopplerAlgo
from std_msgs.msg import MultiArrayDimension, Float32MultiArray
from std_msgs.msg import Header
import threading
import queue
import time
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge
import cv2

def num_rx_antennas_from_rx_mask(rx_mask):
    return bin(rx_mask).count("1")

class RadarNode(Node):
    def __init__(self):
        super().__init__("radar_tr13c_node")

        # Configure QoS for low latency, always latest data
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,  # Faster than RELIABLE
            history=QoSHistoryPolicy.KEEP_LAST,           # Only keep latest
            depth=1,                                      # Queue depth of 1 (latest only)
            durability=QoSDurabilityPolicy.VOLATILE       # Don't persist data
        )

        # Initialize publishers with optimized QoS
        self.radar_pub = self.create_publisher(Float32MultiArray, 'radar_tr13c/data_raw', qos_profile)
        self.image_pub = self.create_publisher(CompressedImage, 'radar_tr13c/image', qos_profile)
        self.bridge = CvBridge()

        # Create radar device
        self.device = DeviceFmcw()

        # Set radar config
        self.config = FmcwSimpleSequenceConfig(
            frame_repetition_time_s=1/20,
            chirp_repetition_time_s=400e-6,
            num_chirps=64,
            tdm_mimo=False,
            chirp=FmcwSequenceChirp(
                start_frequency_Hz=60e9,
                end_frequency_Hz=62e9,
                sample_rate_Hz=2e6,
                num_samples=512,
                rx_mask=7,  # 3 Rx
                tx_mask=1,  # 1 Tx
                tx_power_level=31,
                lp_cutoff_Hz=500000,
                hp_cutoff_Hz=80000,
                if_gain_dB=55,
            ),
        )
        sequence = self.device.create_simple_sequence(self.config)
        self.device.set_acquisition_sequence(sequence)
        self.get_logger().info("Radar device configured and started acquisition")

        # Thread-safe queue to hold latest frame (size 1 = always latest)
        self.latest_frame_queue = queue.Queue(maxsize=1)
        
        # Control flags
        self.running = True
        self.count = 0

        # Start acquisition thread
        self.acquisition_thread = threading.Thread(target=self.acquisition_loop, daemon=True)
        self.acquisition_thread.start()

        # Setup timer for publishing at fixed rate
        timer_period = self.config.frame_repetition_time_s
        self.timer = self.create_timer(timer_period, self.timer_callback)

        self.get_logger().info("Radar node initialized with low-latency configuration")

    def acquisition_loop(self):
        """Continuously acquire frames in background thread"""
        while self.running:
            try:
                frame_contents = self.device.get_next_frame()
                adc_data = np.array(frame_contents[0])  # Shape: (3, 128, 512)
                
                # Always put latest frame, discarding old ones
                try:
                    # Remove old frame if queue is full
                    if self.latest_frame_queue.full():
                        try:
                            self.latest_frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    
                    # Add latest frame
                    self.latest_frame_queue.put_nowait(adc_data)
                    
                except queue.Full:
                    # This shouldn't happen with maxsize=1 and get_nowait above, but just in case
                    self.get_logger().warn("Frame queue full, skipping frame")
                    
            except Exception as e:
                if self.running:  # Only log if we're not shutting down
                    self.get_logger().error(f"Error in acquisition loop: {str(e)}")
                    time.sleep(0.01)  # Brief pause to prevent spam

    def timer_callback(self):
        """Publish the latest available frame"""
        try:
            # Get the most recent frame (non-blocking)
            try:
                latest_frame = self.latest_frame_queue.get_nowait()
                self.publish_raw_data(latest_frame)
                # self.count += 1
                
                # if self.count % 100 == 0:  # Log every 100 frames
                #     self.get_logger().info(f"Published {self.count} radar frames")
                    
            except queue.Empty:
                self.get_logger().warn("No new radar data available for publishing")
                
        except Exception as e:
            self.get_logger().error(f"Error in timer callback: {str(e)}")

    def _make_header(self, frame_id):
        h = Header()
        h.stamp = self.get_clock().now().to_msg()
        h.frame_id = frame_id
        return h

    def publish_raw_data(self, frame):
        """Publish raw radar data as Float32MultiArray with optimized message size"""
        msg = Float32MultiArray()
        num_rx, num_chirps, num_samples = frame.shape
        
        # Set up multi-array layout
        msg.layout.dim = [
            MultiArrayDimension(label='num_rx', size=num_rx, stride=num_rx*num_chirps*num_samples),
            MultiArrayDimension(label='num_chirps', size=num_chirps, stride=num_chirps*num_samples),
            MultiArrayDimension(label='num_samples', size=num_samples, stride=num_samples),
        ]
        msg.layout.data_offset = 0
        
        # Convert to float32 explicitly and flatten
        frame_float32 = frame.astype(np.float32)
        msg.data = frame_float32.ravel().tolist()
        
        # Publish with timestamp
        self.radar_pub.publish(msg)
        
        
        num_samples_per_chirp = 512
        num_chirps_per_frame = 64
        num_rx_antennas = 3
        num_beams = 64
        doppler = DopplerAlgo(num_samples=num_samples_per_chirp, num_chirps_per_frame=64, num_ant=num_rx_antennas, mti_alpha=0.0)
        dbf = DigitalBeamForming(num_antennas=num_rx_antennas, num_beams=64, max_angle_degrees=60, d_by_lambda=0.5)
        rd_spectrum = np.zeros((num_samples_per_chirp, 2*num_chirps_per_frame, num_rx_antennas), dtype=complex)
        beam_range_energy = np.zeros((num_samples_per_chirp, num_beams))
        for i_ant in range(num_rx_antennas): # For each antenna
            # Current RX antenna (num_samples_per_chirp x num_chirps_per_frame)
            mat = frame[i_ant, :, :]

            # Compute Doppler spectrum
            dfft_dbfs = doppler.compute_doppler_map(mat, i_ant)
            rd_spectrum[:,:,i_ant] = dfft_dbfs

            # _, distance_data = algo.compute_distance(mat)
            # skip = 15
            # bandwidth_hz = 3.5e9
            # fft_size = config.chirp.num_samples * 2
            # range_bin_length = c / (2 * bandwidth_hz * fft_size / config.chirp.num_samples)
            # distance_peak = np.argmax(distance_data[skip:])
            # distance_peak_m = range_bin_length * (distance_peak + skip)
            # max_distance[i_ant] = distance_peak_m
        
        rd_beam_formed = dbf.run(rd_spectrum)
        for i_beam in range(num_beams):
            doppler_i = rd_beam_formed[:,:,i_beam]
            beam_range_energy[:,i_beam] += np.linalg.norm(doppler_i, axis=1) / np.sqrt(num_beams)
        beam_range_energy = beam_range_energy[15:,:]

        # percentile_10 = np.percentile(beam_range_energy, 10)  # 10%分位数
        # beam_range_energy = np.clip(beam_range_energy, percentile_10, np.inf) 
        max_energy = np.max(beam_range_energy)
        scale = 150
        beam_range_energy = scale*(beam_range_energy/max_energy-1)
        # ========== 处理雷达数据 ==========
        # 归一化数据到0-255
        data_min = np.min(beam_range_energy)
        data_max = np.max(beam_range_energy)
        img_data = ((beam_range_energy - data_min) / (data_max - data_min) * 255).astype(np.uint8)
        
        # 应用颜色映射
        radar_colored = cv2.applyColorMap(img_data, cv2.COLORMAP_JET)
        radar_colored = cv2.flip(radar_colored, 0) 
        radar_colored = cv2.flip(radar_colored, 1)
        radar_resized = cv2.resize(radar_colored, (300, 300))  # 调整大小
        
        try:
            success, encoded_img = cv2.imencode('.jpg', radar_resized)
            if success:
                comp_msg = CompressedImage()
                comp_msg.header.stamp = self.get_clock().now().to_msg()
                comp_msg.header.frame_id = "radar_frame"
                comp_msg.format = "jpeg"
                comp_msg.data = encoded_img.tobytes()
                self.image_pub.publish(comp_msg)
        except Exception as e:
            self.get_logger().error(f"Compressed image publish failed: {str(e)}")

    def destroy_node(self):
        """Clean shutdown"""
        self.get_logger().info("Shutting down radar node...")
        
        # Stop the acquisition loop
        self.running = False
        
        # Wait for acquisition thread to finish
        if hasattr(self, 'acquisition_thread') and self.acquisition_thread.is_alive():
            self.acquisition_thread.join(timeout=2.0)
        
        # Stop radar acquisition
        try:
            self.device.stop_acquisition()
            self.get_logger().info("Acquisition stopped. Sensor info: " + str(self.device.get_sensor_information()))
        except Exception as e:
            self.get_logger().error(f"Error stopping acquisition: {str(e)}")
        
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    radar_node = RadarNode()
    try:
        rclpy.spin(radar_node)
    except KeyboardInterrupt:
        radar_node.get_logger().info("Keyboard interrupt received")
    except Exception as e:
        radar_node.get_logger().error(f"Unexpected error: {str(e)}")
    finally:
        radar_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
