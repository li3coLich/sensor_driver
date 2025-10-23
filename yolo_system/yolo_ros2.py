#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CameraInfo, CompressedImage
# from geometry_msgs.msg import Point
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from std_msgs.msg import Header
from cv_bridge import CvBridge
import tf2_ros
from geometry_msgs.msg import TransformStamped
from geometry_msgs.msg import PoseArray, Pose


from pathlib import Path
import cv2
import depthai as dai
import numpy as np
import time
import pickle

class DepthAISpatialDetectionNode(Node):
    def __init__(self):
        super().__init__('depthai_spatial_detection_node')
        
        # Declare parameters
        self.declare_parameter('model_path', 'yolov11n_openvino_2021.4_5shave.blob')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('iou_threshold', 0.5)
        self.declare_parameter('depth_lower_threshold', 100)
        self.declare_parameter('depth_upper_threshold', 5000)
        self.declare_parameter('frame_id', 'oak_camera_frame')
        self.declare_parameter('publish_images', True)
        self.declare_parameter('save_detections', False)
        
        # Get parameters
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.confidence_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.iou_threshold = self.get_parameter('iou_threshold').get_parameter_value().double_value
        self.depth_lower_threshold = self.get_parameter('depth_lower_threshold').get_parameter_value().integer_value
        self.depth_upper_threshold = self.get_parameter('depth_upper_threshold').get_parameter_value().integer_value
        self.frame_id = self.get_parameter('frame_id').get_parameter_value().string_value
        self.publish_images = self.get_parameter('publish_images').get_parameter_value().bool_value
        self.save_detections = self.get_parameter('save_detections').get_parameter_value().bool_value
        
        # Initialize CV bridge
        self.cv_bridge = CvBridge()
        
        # Setup QoS profile
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # Publishers
        # self.detection_pub = self.create_publisher(Detection2DArray, '/depthai/detections', qos)
        
        if self.publish_images:
            # self.rgb_pub = self.create_publisher(CompressedImage, '/depthai/rgb/image_raw', qos)
            self.rgb_annotated_pub = self.create_publisher(CompressedImage, '/depthai/rgb/image_annotated', qos)
        self.person_points_pub = self.create_publisher(PoseArray, '/depthai/pose_array', qos)
            # self.depth_pub = self.create_publisher(Image, '/depthai/depth/image_raw', qos)
            # self.depth_colorized_pub = self.create_publisher(Image, '/depthai/depth/image_colorized', qos)
            # self.camera_info_pub = self.create_publisher(CameraInfo, '/depthai/rgb/camera_info', qos)
        
        # TF broadcaster for detected persons
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        
        # COCO labels (YOLO format)
        self.label_map = [
            "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train",
            "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
            "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie",
            "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
            "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
            "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
            "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor",
            "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
            "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
            "teddy bear", "hair drier", "toothbrush"
        ]
        
        # Storage for person detections (if saving enabled)
        self.person_detections = []
        
        # Setup DepthAI pipeline
        self.setup_pipeline()
        
        # Start the detection loop
        self.timer = self.create_timer(1/15.0, self.detection_callback)  # High frequency timer
        
        self.get_logger().info(f'DepthAI Spatial Detection Node started')
        self.get_logger().info(f'Model: {self.model_path}')
        self.get_logger().info(f'Frame ID: {self.frame_id}')
    
    def setup_pipeline(self):
        """Setup the DepthAI pipeline"""
        # Resolve model path
        if not Path(self.model_path).is_absolute():
            nn_blob_path = str((Path(__file__).parent / Path(self.model_path)).resolve())
        else:
            nn_blob_path = self.model_path
            
        if not Path(nn_blob_path).exists():
            raise FileNotFoundError(f'Model file not found: {nn_blob_path}')
        
        # Create pipeline
        self.pipeline = dai.Pipeline()
        
        # Define sources and outputs
        cam_rgb = self.pipeline.create(dai.node.ColorCamera)
        spatial_detection_network = self.pipeline.create(dai.node.YoloSpatialDetectionNetwork)
        mono_left = self.pipeline.create(dai.node.MonoCamera)
        mono_right = self.pipeline.create(dai.node.MonoCamera)
        stereo = self.pipeline.create(dai.node.StereoDepth)
        
        # Create outputs
        xout_rgb = self.pipeline.create(dai.node.XLinkOut)
        xout_nn = self.pipeline.create(dai.node.XLinkOut)
        xout_depth = self.pipeline.create(dai.node.XLinkOut)
        
        xout_rgb.setStreamName("rgb")
        xout_nn.setStreamName("detections")
        xout_depth.setStreamName("depth")
        
        # Camera properties
        cam_rgb.setPreviewSize(512, 288)
        cam_rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam_rgb.setInterleaved(False)
        cam_rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        
        # Mono camera properties
        mono_left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        mono_left.setCamera("left")
        mono_right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        mono_right.setCamera("right")
        
        # Stereo depth properties
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        stereo.setOutputSize(mono_left.getResolutionWidth(), mono_left.getResolutionHeight())
        stereo.setSubpixel(True)
        
        # Neural network properties
        spatial_detection_network.setBlobPath(nn_blob_path)
        spatial_detection_network.setConfidenceThreshold(self.confidence_threshold)
        spatial_detection_network.input.setBlocking(False)
        spatial_detection_network.setBoundingBoxScaleFactor(0.5)
        spatial_detection_network.setDepthLowerThreshold(self.depth_lower_threshold)
        spatial_detection_network.setDepthUpperThreshold(self.depth_upper_threshold)
        
        # YOLO specific parameters
        spatial_detection_network.setNumClasses(80)
        spatial_detection_network.setCoordinateSize(4)
        spatial_detection_network.setAnchors([])
        spatial_detection_network.setAnchorMasks({})
        spatial_detection_network.setIouThreshold(self.iou_threshold)
        
        # Linking
        mono_left.out.link(stereo.left)
        mono_right.out.link(stereo.right)
        cam_rgb.preview.link(spatial_detection_network.input)
        spatial_detection_network.passthrough.link(xout_rgb.input)
        spatial_detection_network.out.link(xout_nn.input)
        stereo.depth.link(spatial_detection_network.inputDepth)
        spatial_detection_network.passthroughDepth.link(xout_depth.input)
        
        # Connect to device
        self.device = dai.Device(self.pipeline)
        
        # Output queues
        self.preview_queue = self.device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        self.detection_queue = self.device.getOutputQueue(name="detections", maxSize=4, blocking=False)
        self.depth_queue = self.device.getOutputQueue(name="depth", maxSize=4, blocking=False)
        
        # Performance tracking
        self.start_time = time.monotonic()
        self.counter = 0
        self.fps = 0.0
        
    def detection_callback(self):
        """Main detection callback"""
        try:
            # Get frames from queues
            in_preview = self.preview_queue.tryGet()
            in_det = self.detection_queue.tryGet()
            depth = self.depth_queue.tryGet()
            
            if in_preview is None or in_det is None or depth is None:
                return
                
            # Get current timestamp
            current_time = self.get_clock().now()
            
            # Update FPS counter
            self.counter += 1
            current_monotonic_time = time.monotonic()
            if (current_monotonic_time - self.start_time) > 1:
                self.fps = self.counter / (current_monotonic_time - self.start_time)
                self.counter = 0
                self.start_time = current_monotonic_time
            
            # Get frames
            frame = in_preview.getCvFrame()
            # depth_frame = depth.getFrame()  # values in millimeters
            detections = in_det.detections
            
            # Process depth frame for visualization
            # depth_colorized = self.colorize_depth(depth_frame)
            
            # Create detection message
            detection_msg = Detection2DArray()
            detection_msg.header.stamp = current_time.to_msg()
            detection_msg.header.frame_id = self.frame_id
            
            # Process detections
            height, width = frame.shape[:2]
            person_count = 0
            
            # Create annotated frame (copy of original)
            annotated_frame = frame.copy()
            
            person_points = PoseArray()
            person_points.header.stamp = current_time.to_msg()
            person_points.header.frame_id = self.frame_id
            
            for detection in detections:
                # Get label
                try:
                    label = self.label_map[detection.label]
                except IndexError:
                    label = f"class_{detection.label}"
                
                # Create Detection2D message
                # det_2d = Detection2D()
                # det_2d.header = detection_msg.header
                
                # # Bounding box
                # det_2d.bbox.center.x = (detection.xmin + detection.xmax) * width / 2.0
                # det_2d.bbox.center.y = (detection.ymin + detection.ymax) * height / 2.0
                # det_2d.bbox.size_x = (detection.xmax - detection.xmin) * width
                # det_2d.bbox.size_y = (detection.ymax - detection.ymin) * height
                

                # hyp.pose.pose.position.z = -detection.spatialCoordinates.y / 1000.0  # Convert mm to meters
                
                # det_2d.results.append(hyp)
                # detection_msg.detections.append(det_2d)
                
                # Draw annotations on the annotated frame

                
                # Log person detections and publish TF
                if label == "person":
                    
                    if self.publish_images:
                        self.draw_detection(annotated_frame, detection, label, width, height)
                    # Object hypothesis
                    hyp = ObjectHypothesisWithPose()
                    hyp.hypothesis.class_id = label
                    hyp.hypothesis.score = detection.confidence
                    point = Pose()
                    # 3D position (spatial coordinates)
                    hyp.pose.pose.position.x = detection.spatialCoordinates.z / 1000.0  # Convert mm to meters
                    hyp.pose.pose.position.y = -detection.spatialCoordinates.x / 1000.0  # Convert mm to meters
                    point.position.x = hyp.pose.pose.position.x
                    point.position.y = hyp.pose.pose.position.y
                    point.position.z = float(person_count)
                    if point.position.x != 0:
                        print(person_count)
                        point.position.x = point.position.x - float(0.3)
                        person_points.poses.append(point)
                        
                        person_count += 1
                        self.get_logger().info(
                            f'Person detected - X: {hyp.pose.pose.position.x:.2f}m, '
                            f'Y: {hyp.pose.pose.position.y:.2f}m, Z: {hyp.pose.pose.position.z:.2f}m'
                        )
                        
                        # Publish TF for person
                        self.publish_person_tf(hyp.pose.pose.position, person_count, current_time)
                    
                    # Save detection if enabled
                    # if self.save_detections:
                    #     self.person_detections.append([
                    #         detection.spatialCoordinates.z,
                    #         detection.spatialCoordinates.x,
                    #         detection.spatialCoordinates.y,
                    #         time.time()
                    #     ])
            
            # Publish detection results
            # self.detection_pub.publish(detection_msg)
            
            # Publish images if enabled
            if self.publish_images:
                self.publish_images_and_info(frame, annotated_frame, None, None, current_time)
            self.person_points_pub.publish(person_points)
                
        except Exception as e:
            self.get_logger().error(f'Error in detection callback: {str(e)}')
    
    def colorize_depth(self, depth_frame):
        """Colorize depth frame for visualization"""
        depth_downscaled = depth_frame[::4]
        if np.all(depth_downscaled == 0):
            min_depth = 0
        else:
            min_depth = np.percentile(depth_downscaled[depth_downscaled != 0], 1)
        max_depth = np.percentile(depth_downscaled, 99)
        depth_colorized = np.interp(depth_frame, (min_depth, max_depth), (0, 255)).astype(np.uint8)
        depth_colorized = cv2.applyColorMap(depth_colorized, cv2.COLORMAP_HOT)
        return depth_colorized
    
    def draw_detection(self, frame, detection, label, width, height):
        """Draw detection on frame"""
        x1 = int(detection.xmin * width)
        x2 = int(detection.xmax * width)
        y1 = int(detection.ymin * height)
        y2 = int(detection.ymax * height)
        
        color = (255, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1 + 10, y1 + 20), cv2.FONT_HERSHEY_TRIPLEX, 0.5, color)
        cv2.putText(frame, f"{detection.confidence*100:.1f}%", (x1 + 10, y1 + 35), cv2.FONT_HERSHEY_TRIPLEX, 0.5, color)
        cv2.putText(frame, f"X: {int(detection.spatialCoordinates.x)}mm", (x1 + 10, y1 + 50), cv2.FONT_HERSHEY_TRIPLEX, 0.5, color)
        cv2.putText(frame, f"Y: {int(detection.spatialCoordinates.y)}mm", (x1 + 10, y1 + 65), cv2.FONT_HERSHEY_TRIPLEX, 0.5, color)
        # cv2.putText(frame, f"Z: {int(detection.spatialCoordinates.z)}mm", (x1 + 10, y1 + 80), cv2.FONT_HERSHEY_TRIPLEX, 0.5, color)
        
        # Add FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (2, frame.shape[0] - 4), cv2.FONT_HERSHEY_TRIPLEX, 0.4, color)
    
    def publish_person_tf(self, position, person_id, timestamp):
        """Publish TF transform for detected person"""
        t = TransformStamped()
        t.header.stamp = timestamp.to_msg()
        t.header.frame_id = self.frame_id
        t.child_frame_id = f'person_{person_id}'
        
        t.transform.translation.x = position.x
        t.transform.translation.y = position.y
        t.transform.translation.z = position.z
        t.transform.rotation.w = 1.0  # No rotation
        
        self.tf_broadcaster.sendTransform(t)
    
    def publish_images_and_info(self, rgb_frame, annotated_frame, depth_frame, depth_colorized, timestamp):
        """Publish images and camera info"""
        try:
            # Publish raw RGB image (no annotations)
            # rgb_msg = self.cv_bridge.cv2_to_compressed_imgmsg(rgb_frame)
            # rgb_msg.header.stamp = timestamp.to_msg()
            # rgb_msg.header.frame_id = self.frame_id
            # self.rgb_pub.publish(rgb_msg)
            
            # Publish annotated RGB image (with bounding boxes, labels, coordinates)
            rgb_annotated_msg = self.cv_bridge.cv2_to_compressed_imgmsg(annotated_frame)
            rgb_annotated_msg.header.stamp = timestamp.to_msg()
            rgb_annotated_msg.header.frame_id = self.frame_id
            self.rgb_annotated_pub.publish(rgb_annotated_msg)
            
            # Publish depth image (raw)
            # depth_msg = self.cv_bridge.cv2_to_imgmsg(depth_frame, encoding='16UC1')
            # depth_msg.header.stamp = timestamp.to_msg()
            # depth_msg.header.frame_id = self.frame_id
            # self.depth_pub.publish(depth_msg)
            
            # Publish colorized depth
            # depth_color_msg = self.cv_bridge.cv2_to_imgmsg(depth_colorized, encoding='bgr8')
            # depth_color_msg.header.stamp = timestamp.to_msg()
            # depth_color_msg.header.frame_id = self.frame_id
            # self.depth_colorized_pub.publish(depth_color_msg)
            
            # Publish camera info (basic info)
            # camera_info = CameraInfo()
            # camera_info.header.stamp = timestamp.to_msg()
            # camera_info.header.frame_id = self.frame_id
            # camera_info.width = rgb_frame.shape[1]
            # camera_info.height = rgb_frame.shape[0]
            # self.camera_info_pub.publish(camera_info)
            
        except Exception as e:
            self.get_logger().error(f'Error publishing images: {str(e)}')
    
    def destroy_node(self):
        """Clean up on shutdown"""
        if self.save_detections and self.person_detections:
            try:
                self.get_logger().info('Finished')
            except Exception as e:
                self.get_logger().error(f'Error saving detections: {str(e)}')
        
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = DepthAISpatialDetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        if 'node' in locals():
            node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()