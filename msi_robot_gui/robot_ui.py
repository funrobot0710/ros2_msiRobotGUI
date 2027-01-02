#!/usr/bin/env python

from __future__ import print_function

import signal
import threading
import math
import time

import sys
import rclpy
import numpy
import cv2

from rclpy.node           import Node
from rclpy.qos            import qos_profile_default, qos_profile_sensor_data, ReliabilityPolicy
from rclpy.action         import ActionClient
from rclpy.signals        import SignalHandlerOptions

from std_msgs.msg         import String, Float32, Float32MultiArray
from action_msgs.msg      import GoalStatus

# Behaviors run in the C++ package msi_robot_behavior: the GUI sends a Task to
# algorithm_task, which dispatches it (e.g. "move_to" -> behavior_move_to_target)
from msi_robot_behavior_interfaces.action import Task

from geometry_msgs.msg    import Point
from geometry_msgs.msg    import PoseStamped
from geometry_msgs.msg    import Twist
from geometry_msgs.msg    import TwistStamped

from ackermann_msgs.msg   import AckermannDriveStamped

from PyQt5                import QtCore, QtGui, QtWidgets
from PyQt5.QtCore         import pyqtSignal, Qt, QTimer, QTime
from PyQt5.QtWidgets      import QApplication, QMainWindow, QTextEdit

#from robot_interfaces.msg import BridgeStringMultiArray, BridgeBoolMultiArray, BridgeFloat32MultiArray, BridgeJointStateWithAccel

from nav_msgs.msg         import Odometry
from sensor_msgs.msg      import Image, LaserScan, PointCloud2
from sensor_msgs_py       import point_cloud2
from cv_bridge            import CvBridge, CvBridgeError

from .submodule.UI_window import Ui_MainWindow
from .submodule.laser_view import LASERS
from .submodule.drone_panel import DronePanel
from .submodule.slam_view import LANDMARKS_TOPIC, POSE_TOPIC, SlamSettingDialog
from .submodule import robot_config, map_capture
#from omni.isaac.sensor import Camera


if sys.platform == 'win32':
    import msvcrt
else:
    import termios
    import tty

TwistMsg = Twist

GUI_VERISON="Car_20261216_1"
GUI_NAME   ="Nav3_"

TASK_ACTION_NAME = '/msi_algorithm/task'   # served by msi_robot_behavior/algorithm_task
UPDATE_WARNING_SEC = 2.0   # s, odometry/camera/laser not updated for longer than this: orange
UPDATE_DANGER_SEC  = 5.0   # s, odometry/camera/laser not updated for longer than this: red
STATUS_COLOR = {"safe": "green", "warning": "#fcae1e", "danger": "#fa4949", "off": "#646262"}
# 三個鏡頭畫面 (上、中、下) 啟動時訂閱的 topic；在畫面上點選 topic 後改為只訂閱所選的那一個
# 無人機 (Isaac drone_ros2.py)：上 = 前方，中 = 下方，後方共用 /rear
CAMERA_DEFAULT_TOPICS = (
    ("/front_left/color/image_raw",  "/front/color/image_raw"),
    ("/front_right/color/image_raw", "/down/color/image_raw"),
    ("/rear/color/image_raw",),
)
# 無人機操作視窗的最大速度，與 Isaac 的 drone_ros2.py 相同
DRONE_LIMIT_HORIZONTAL = 2.0   # m/s
DRONE_LIMIT_VERTICAL   = 1.0   # m/s
DRONE_LIMIT_TURN       = 2.0   # rad/s

ICON_SIZE = 15   # px, size of a normal target/assign icon (small path icons are 8 px)

def RTOD(radian):
    return radian/0.0174533

def DTOR(degree):
    return degree*0.0174533

def NormalDeg(degree):
    while degree<0:
        degree+=360
    while degree>360:
        degree-=360
    return degree

def Pos2Str(x, y, a):
    tmpStr = String()
    if(abs(a)>=10):
        tmpStr.data ="("+str(x)+","+str(y)+")"
    else:
        tmpStr.data ="("+str(x)+","+str(y)+","+str(a)+")"
    return tmpStr.data

def Speed2Str(lv, av):
    tmpStr = String()
    tmpStr.data ="lv:"+str(lv)+", av:"+str(av)+" ("+str(round(RTOD(av),1))+")"
    return tmpStr.data

def Double2Str(val):
    tmpStr = String()
    tmpStr.data = str(round(val, 2)).rjust(8)
    return tmpStr.data

def Map2Str(x, y):
    tmpStr = String()
    tmpStr.data ="["+str(x).rjust(8," ")+","+str(y).rjust(8," ")+"]"
    return tmpStr.data

def DistanceP2P(x1,y1,x2,y2):
    dx = x1 - x2
    dy = y1 - y2
    return math.sqrt(dx**2 + dy**2)

def Size2Str(inStr, w, h):
    tmpStr = String()
    tmpStr.data =inStr+" w:"+str(w)+", h:"+str(h)
    return tmpStr.data

def quaternion_to_yaw(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    return -math.atan2(t3, t4)

def getKey(settings, timeout):
    if sys.platform == 'win32':
        # getwch() returns a string on Windows
        key = msvcrt.getwch()
    else:
        tty.setraw(sys.stdin.fileno())
        # sys.stdin.read() returns a string on Linux
        rlist, _, _ = select([sys.stdin], [], [], timeout)
        if rlist:
            key = sys.stdin.read(1)
        else:
            key = ''
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

def saveTerminalSettings():
    if sys.platform == 'win32':
        return None
    return termios.tcgetattr(sys.stdin)

def restoreTerminalSettings(old_settings):
    if sys.platform == 'win32':
        return
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)


class UIController(Node, QMainWindow):
    log_signal = pyqtSignal(str)

    # 機器位置轉地圖位置
    def World2Map(self, wx, wy):
        self.transMap_x = int(round((wx - self.ui.mapOrigin_x) / self.ui.mapResolution, 0)) # 化為地圖單位
        self.transMap_y = self.ui.viewer_mapHeight-(int(round((wy - self.ui.mapOrigin_y) / self.ui.mapResolution, 0)))
    
    # 地圖位置轉機器位置
    def Map2World(self, mx, my, inverse=False):
        if inverse==True:
            my=self.ui.viewer_mapHeight-my
        self.transPos_x = round((mx * self.ui.mapResolution) + self.ui.mapOrigin_x, 2)
        self.transPos_y = round((my * self.ui.mapResolution) + self.ui.mapOrigin_y, 2)

    def Cmd2Str(self):
        if self.cur_cmdIdx < 999:
            self.cur_cmdIdx+=1
        else:
            self.cur_cmdIdx =0
        tmpStr = String()
        tmpStr.data =GUI_NAME+ format(self.cur_cmdIdx, '03d')

        return tmpStr.data

    def Target2Str(self):
        tmpStr = String()
        tmpStr.data =self.cur_command+" - ( "+str(self.target_x)+", "+str(self.target_y)+") " + str(self.target_i+1)+"/"+str(self.target_n+1)
        return tmpStr.data

    def __init__(self):
        super().__init__('ui_controller')
        QMainWindow.__init__(self)

        # 機器參數設定檔 (~/.config/msi_robot_gui/robot_config.yaml)，每次啟動讀取
        for level, text in robot_config.load():
            if level == "warn":
                self.get_logger().warn(text)
            else:
                self.get_logger().info(text)
        self.odom_motion = robot_config.MotionEstimator()   # 由 /odom 判斷前進/後退 (車燈)

        # self.ui2 = Ui_MainWindow()

        # self.ui2.testUi(self)

        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        self.random_i = 0

        # information
        self.cur_command= ""   # API-Job 任務名稱 (Remote、Dock、Path follow … etc)
        self.cur_name   = ""   # API-Job 所夾帶的任務名稱，由使用者產生。
        self.cur_status = ""   # 機器目前狀態，任務期間為執行的行為 (Remote、Dock、Path follow … etc)，任務結束則為停止 (Stop)。
        self.cur_info   = ""   # 機器目前訊息，任務期間為當下狀態，如：遭遇障礙物、轉向、暫停…等。任務結束則為成功與否 (Success or etc)。
        self.cur_cmdIdx = 0

        self.acc_drive_linear  = 1.0
        self.acc_drive_angular = DTOR(1.0)

        self.inc_drive_linear  = 0.1
        self.inc_drive_angular = DTOR(1.0)

        self.cur_drive_linear  = 0.0
        self.cur_drive_angular = 0.0
        self.cur_drive_lateral  = 0.0   # 左移為正，只有無人機使用
        self.cur_drive_vertical = 0.0   # 上升為正，只有無人機使用

        # should come from configure setting
        # self.cfg_maximum_linear  = self.get_parameter('cfg_maximum_linear').get_parameter_value()
        self.cfg_maximum_linear  = 5.0
        self.cfg_maximum_angular = DTOR(75)

        #print(str(self.cfg_maximum_linear))

        self.cfg_warning_linear  = 1.5
        self.cfg_warning_angular = DTOR(45)

        self.cfg_danger_linear   = 0.2
        self.cfg_danger_angular  = DTOR(10)
        self.kp_steering         = 2.0

        self.mouse_mode = "none"
        self.mouse_x    = 0.0
        self.mouse_y    = 0.0
        self.mouse_a    = 0.0
        self.mouseMap_x = 0
        self.mouseMap_y = 0

        self.slam_x = 0.0
        self.slam_y = 0.0
        self.slam_a = 0.0
        self.slamMap_x = 0
        self.slamMap_y = 0

        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_a = 0.0

        self.transPos_x= 0.0
        self.transPos_y= 0.0
        self.transMap_x= 0
        self.transMap_y= 0
        
        self.assign_i    =-1   # assign path
        self.assign_n    =-1
        self.target_i    =-1   # current index
        self.target_n    =-1   # target number
        self.target_x    = 0.0
        self.target_y    = 0.0
        self.target_a    = 0.0
        self.targetMap_x = 0
        self.targetMap_y = 0

        self.is_active = False
        self.is_locate = False

        # [新增] 目標佇列 (用來存一連串的點)
        # self.goal_queue = []
        self.dist_tolerance = 0.20 # 容許誤差 (0.2m)

        # MoveTo behavior (C++: msi_robot_behavior/algorithm_task -> behavior_move_to_target)
        self.m2t_client      = ActionClient(self, Task, TASK_ACTION_NAME)
        self.m2t_goal_handle = None
        self.m2t_slots       = []   # target_p index for each target of the running goal
        self.m2t_seq         = 0    # increases on every send/cancel, stale callbacks are ignored
        self.m2t_mode        = "M2T"   # "M2T" (Set target -> move_to) or "PathFollow" (Assign path -> path_follow)

        # Initialize ROS publishers
        self.ackermann_publisher  = self.create_publisher(AckermannDriveStamped, 'ackermann_cmd', 10)

        node = rclpy.create_node('teleop_twist_keyboard')
        self.teleopTwist_publisher= node.create_publisher(Twist, 'cmd_vel', qos_profile_default)

        ### important!!!! or odometry won't update
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.spin_ros)
        self.timer.start(100)

        # activation_power_button 的背景顏色 = odometry 更新狀態
        self.odom_update_time = None   # 最後一次收到 odometry 的時間，None = 尚未收到
        # 鏡頭、雷射按鈕：選取時顯示更新狀態，未選取時為灰色
        self.image_update_time = [None, None, None]
        self.laser_update_time = [None, None]
        self.ui.viewerSensor_camera_button.clicked.connect(self.update_sensor_status)
        self.ui.viewerSensor_laser_button.clicked.connect(self.update_sensor_status)
        self.update_sensor_status()

        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.update_odom_status)
        self.status_timer.timeout.connect(self.update_sensor_status)
        self.status_timer.timeout.connect(self.update_drone_panel)
        self.status_timer.start(200)

        # callback
        self.log_subscriber      = self.create_subscription(String, '/log_publisher', self.log_callback, 10)
        self.odometry_subscriber = self.create_subscription(Odometry, '/odom', self.callback_odometry, 10)
        self.camera_subscribers  = [[], [], []]
        self.camera_topics       = [None, None, None]   # 各畫面目前顯示的 topic，None = 尚未顯示
        self.camera_error_topics = set()                # 已回報過格式錯誤的 topic，避免重複洗版
        for frame_id, topics in enumerate(CAMERA_DEFAULT_TOPICS):
            for topic in topics:
                self.subscribe_camera(frame_id, topic, 10)
        for frame_id, frame in enumerate((self.ui.viewerCamera_0_frame, self.ui.viewerCamera_1_frame, self.ui.viewerCamera_2_frame)):
            frame.setCursor(Qt.PointingHandCursor)
            frame.mousePressEvent = lambda event, i=frame_id: self.show_camera_topics(event, i)
        self.laser0_subscriber   = self.create_subscription(LaserScan, LASERS[0]["topic"], lambda msg: self.callback_laser(msg, 0), qos_profile_sensor_data)
        self.laser1_subscriber   = self.create_subscription(LaserScan, LASERS[1]["topic"], lambda msg: self.callback_laser(msg, 1), qos_profile_sensor_data)
        # 沒顯示 SLAM 地圖時也持續接收，切換過去才有完整的軌跡
        self.landmark_subscriber = self.create_subscription(PointCloud2, LANDMARKS_TOPIC, self.callback_landmarks, qos_profile_sensor_data)
        self.slamPose_subscriber = self.create_subscription(Odometry, POSE_TOPIC, self.callback_slamPose, qos_profile_sensor_data)
        # self.image0_subscriber   = self.create_subscription(Image, '/camera_space8/camera8/color/image_raw', self.callback_image0, 10)
        # self.image1_subscriber   = self.create_subscription(Image, '/navi_cam', self.callback_image1, 10)
        # self.image2_subscriber   = self.create_subscription(Image, '/camera_space9/camera9/color/image_raw', self.callback_image2, 10)
        # self.image2_subscriber = self.create_subscription(Image, '/navi_cam', self.callback_image2, 10)
        # /camera/camera/color/image_raw
        # Connect the log signal to the log display method
        self.log_signal.connect(self.display_log_message)
        
        # Connect
        # Activation
        self.ui.menu_info_button.clicked.connect(lambda: self.nav3_function(self.ui.menu_info_button))
        self.ui.menu_help_button.clicked.connect(lambda: self.nav3_function(self.ui.menu_help_button))

        self.ui.activation_set_button.clicked.connect(lambda: self.activate_robot(self.ui.activation_set_button))
        self.ui.activation_load_button.clicked.connect(lambda: self.activate_loadFile(self.ui.activation_load_button))
        self.ui.activation_power_button.clicked.connect(lambda: self.activate_command(self.ui.activation_power_button, "power"))        
        self.ui.activation_play_pause_button.clicked.connect(lambda: self.activate_command(self.ui.activation_play_pause_button, "play/resume"))
        self.ui.activation_reset_button.clicked.connect(lambda: self.activate_command(self.ui.activation_reset_button, "reset"))
        self.ui.activation_undo_button.clicked.connect(lambda: self.activate_command(self.ui.activation_undo_button, "undo")) # Undo（復原）
        self.ui.activation_redo_button.clicked.connect(lambda: self.activate_command(self.ui.activation_undo_button, "redo")) # Redo（重做）        

        self.ui.viewerMap_findMouse_button.clicked.connect(lambda: self.viewer_mapFind(self.ui.viewerMap_findMouse_button, "mouse"))
        self.ui.viewerMap_findCar_button.clicked.connect(lambda: self.viewer_mapFind(self.ui.viewerMap_findCar_button, "car"))
        self.ui.viewerMap_findTarget_button.clicked.connect(lambda: self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "target"))
        self.ui.viewerMap_zoomOut_button.clicked.connect(lambda: self.ui.viewer_mapZoom(self.ui.viewerMap_zoomOut_button, "zoomOut")) # small
        self.ui.viewerMap_zoomIn_button.clicked.connect(lambda: self.ui.viewer_mapZoom(self.ui.viewerMap_zoomIn_button, "zoomIn"))  # big

        # remote control
        self.ui.remoteControl_upRight.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_upRight, "up_right"))
        self.ui.remoteControl_upLeft.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_upLeft, "up_left"))
        self.ui.remoteControl_up.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_up, "upward"))
        self.ui.remoteControl_wheelRight.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_wheelRight, "wheel_right"))
        self.ui.remoteControl_wheelLeft.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_wheelLeft, "wheel_left"))
        self.ui.remoteControl_downRight.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_downRight, "down_right"))
        self.ui.remoteControl_downLeft.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_downLeft, "down_left"))
        self.ui.remoteControl_down.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_down, "downward"))
        self.ui.remoteControl_stop.clicked.connect(lambda: self.command_remote(self.ui.remoteControl_stop, "stop"))

        # Pose control
        self.ui.moveToTarget_set_button.clicked.connect(self.set_m2t_command)
        self.ui.moveToTarget_assign_button.clicked.connect(self.set_pf_command)
        self.drone_panel = None
        self.ui.moveToTarget_drone_button.clicked.connect(self.show_drone_panel)
        # Behavior command
        self.ui.behavior_1_button.clicked.connect(self.stop_segment_command)
        # Sensor detect - setting (Map viewer 點雲高度)
        self.slam_setting_dialog = None
        self.ui.sensorTest_setting.clicked.connect(self.show_slam_setting)

        # SLAM - Get map
        self.get_map_dialog = None
        self.ui.slam_getMap_button.clicked.connect(self.show_get_map)

        # Wheel control
        self.key_command = -100000
        self.cv_bridge = CvBridge() # OpenCV - show image

        self.ui.refreshMapInfo()
        self.ui.menu_info_button.click()
        self.ui.remoteControl_node_button.click()
        self.ui.viewer_mapDrawer.setMouseTracking(True)        # 設定不需要按下滑鼠，就能偵測滑鼠移動
        self.ui.viewer_mapDrawer.mousePressEvent = self.mouse_event
        self.ui.viewer_mapDrawer.mouseMoveEvent  = self.mouse_event
        
        self.mapScale = self.ui.mapResolution
        self.mapWidth = self.ui.viewer_mapWidth
        self.mapHeight= self.ui.viewer_mapHeight

    # Activation
    def update_status(self, update_times):
        """依最久沒更新的一個來源決定狀態；None = 尚未收到。"""
        if None in update_times:
            return "danger"         # 紅
        elapsed = time.monotonic() - min(update_times)
        if elapsed > UPDATE_DANGER_SEC:
            return "danger"         # 紅
        if elapsed > UPDATE_WARNING_SEC:
            return "warning"        # 橘
        return "safe"               # 綠

    def update_odom_status(self):
        state  = self.update_status([self.odom_update_time])
        button = self.ui.activation_power_button
        if button.property("state") != state:
            button.setProperty("state", state)
            self.ui.toggleButtonStyle(button)

    def update_sensor_status(self):
        # 這兩個按鈕的 state 屬性代表是否被選取 ("true")，所以只改顏色
        for button, update_times in ((self.ui.viewerSensor_camera_button, self.image_update_time),
                                     (self.ui.viewerSensor_laser_button,  self.laser_update_time)):
            selected = button.property("state") == "true"
            color = STATUS_COLOR[self.update_status(update_times) if selected else "off"]
            style = f"background-color: {color};"
            if button.styleSheet() != style:
                button.setStyleSheet(style)

    def callback_odometry(self, msg):
        self.odom_update_time = time.monotonic()
        self.update_odom_status()

        # 1. 取得目前位置
        self.odom_x = round(msg.pose.pose.position.x, 2)
        self.odom_y = round(msg.pose.pose.position.y, 2)
        self.odom_a = round(quaternion_to_yaw(msg.pose.pose.orientation), 2)

        # Map viewer：真實軌跡 (quaternion_to_yaw 回傳順時針為正，這裡要逆時針為正)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        yaw_ccw = -quaternion_to_yaw(msg.pose.pose.orientation)
        self.ui.viewer_slamView.setTruthPose(msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_ccw, stamp)

        # 前進/後退 -> 地圖與雷射畫面上的車燈
        motion = self.odom_motion.update(msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_ccw, stamp)
        self.ui.viewerLaser_0_frame.setMotion(motion)
        self.ui.viewerLaser_1_frame.setMotion(motion)

        self.World2Map(self.odom_x, self.odom_y)
        self.slamMap_x = self.transMap_x
        self.slamMap_y = self.transMap_y

        # MoveTo control now runs in msi_robot_behavior (see m2t_* methods)

        if self.mapScale != self.ui.mapResolution:
            for i in range(0, self.ui.getLimitTarget()):
                if i>  self.target_n and i> self.assign_n:
                    break
                if i<= self.target_n:
                    self.update_path(self.ui.target_p[i])
                if i<= self.assign_n:
                    self.update_path(self.ui.assign_p[i])
            self.mapScale = self.ui.mapResolution
            self.mapWidth = self.ui.viewer_mapWidth
            self.mapHeight= self.ui.viewer_mapHeight

        self.update_info()
        self.update_icon()

        if not self.is_locate and not self.ui.isSlamMap():
            self.ui.viewerMap_findCar_button.click()
            self.is_locate = True

    # ---- 鏡頭畫面 ----
    def subscribe_camera(self, frame_id, topic, qos):
        self.camera_subscribers[frame_id].append(self.create_subscription(
            Image, topic, lambda msg: self.callback_image(msg, frame_id, topic), qos))

    def show_camera_topics(self, event, frame_id):
        """在鏡頭畫面上按左鍵：列出所有 image_raw topic。

        粉紅 (置頂) = 這個畫面正在顯示，灰 = 其他畫面正在顯示，藍 = 未顯示。
        """
        if event.button() != Qt.LeftButton:
            return
        topics = sorted(name for name, types in self.get_topic_names_and_types()
                        if name.endswith("image_raw") and "sensor_msgs/msg/Image" in types)
        current = self.camera_topics[frame_id]
        topics.sort(key=lambda topic: topic != current)     # 正在顯示的置頂，其餘維持字母順序
        items = [(topic, "current" if topic == current else "shown" if topic in self.camera_topics else "free",
                  self.count_publishers(topic) > 0) for topic in topics]
        self.ui.showCameraTopicMenu(event.globalPos(), items, lambda topic: self.select_camera_topic(frame_id, topic))

    def select_camera_topic(self, frame_id, topic):
        """frame_id 的畫面改為顯示 topic。"""
        for subscriber in self.camera_subscribers[frame_id]:
            self.destroy_subscription(subscriber)
        self.camera_subscribers[frame_id] = []
        self.camera_topics[frame_id]      = None    # 收到並畫出影像後才算顯示中
        self.camera_error_topics.discard(topic)
        self.image_update_time[frame_id]  = None
        self.ui.clearCamera(frame_id)
        # 有 best effort 的發布者時，reliable 的訂閱會收不到影像
        publishers  = self.get_publishers_info_by_topic(topic)
        best_effort = any(p.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT for p in publishers)
        self.subscribe_camera(frame_id, topic, qos_profile_sensor_data if best_effort else 10)
        # 鏡頭按鈕沒開時不會更新畫面
        if self.ui.viewerSensor_camera_button.property("state") != "true":
            self.ui.clickCameraButton()
        self.update_sensor_status()

    def image_to_rgb(self, msg):
        if msg.encoding in ("rgb8", "8UC3"):
            return self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if msg.encoding in ("16UC1", "mono16", "32FC1", "8UC1"):
            # 深度等單通道影像：依目前畫面的最小、最大值轉成灰階，無效值 (0、nan、inf) 為黑色
            image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough").astype(numpy.float32)
            valid = numpy.isfinite(image) & (image > 0)
            gray  = numpy.zeros(image.shape, numpy.uint8)
            if valid.any():
                low, high   = image[valid].min(), image[valid].max()
                gray[valid] = 55 + 200 * (image[valid] - low) / max(high - low, 1e-6)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")

    def callback_image(self, msg, frame_id, topic):
        self.image_update_time[frame_id] = time.monotonic()
        if self.ui.viewerSensor_camera_button.property("state") != "true":
            return

        try:
            current_image = self.image_to_rgb(msg)
        except (CvBridgeError, cv2.error, ValueError) as e:
            if topic not in self.camera_error_topics:
                self.camera_error_topics.add(topic)
                self.show_log(f"無法顯示 {topic} ({msg.encoding})：{e}")
            return

        self.camera_topics[frame_id] = topic
        self.ui.drawImage(current_image, frame_id)

    def callback_laser(self, msg, laser_id):
        self.laser_update_time[laser_id] = time.monotonic()
        if self.ui.isLaserMode():
            self.ui.drawLaser(msg, laser_id)

    def show_slam_setting(self):
        """sensorTest_setting：開啟 Map viewer 設定小視窗；視窗開著時再按一次則關閉。"""
        if self.slam_setting_dialog is not None and self.slam_setting_dialog.closedByClickJustNow():
            return                 # 這次點擊在按下時已經把視窗關掉了，不要再打開 (= 再按一次就關閉)
        self.get_logger().info("Open Map viewer setting")
        if self.slam_setting_dialog is None:
            self.slam_setting_dialog = SlamSettingDialog(self.ui.viewer_slamView, self)
            # 放在設定按鈕左下方 (按鈕在畫面右上角)，避免被視窗管理員放到主視窗後面或畫面外
            dlg, btn = self.slam_setting_dialog, self.ui.sensorTest_setting
            dlg.adjustSize()
            pos = btn.mapToGlobal(QtCore.QPoint(btn.width() - dlg.width(), btn.height() + 5))
            screen = QApplication.desktop().availableGeometry(btn)
            pos.setX(max(screen.left(), min(pos.x(), screen.right() - dlg.width())))
            pos.setY(max(screen.top(), min(pos.y(), screen.bottom() - dlg.height())))
            dlg.move(pos)
        self.slam_setting_dialog.show()
        self.slam_setting_dialog.raise_()
        self.slam_setting_dialog.activateWindow()

    def show_get_map(self):
        """Get map：輸入地名與寬度，從 OpenStreetMap 擷取地圖。"""
        if self.get_map_dialog is None:
            self.get_map_dialog = map_capture.GetMapDialog(self)
            self.get_map_dialog.captured.connect(self.apply_captured_map)
        self.get_map_dialog.show()
        self.get_map_dialog.raise_()
        self.get_map_dialog.activateWindow()

    def apply_captured_map(self, info):
        """顯示擷取的地圖並設為下次啟動的預設。目標與路徑的世界座標不變，只重算圖示位置。"""
        icons  = self.ui.target_p[:self.target_n+1] + self.ui.assign_p[:self.assign_n+1]
        points = [(b, b.x()*self.mapScale + self.ui.mapOrigin_x,
                      (self.mapHeight - b.y())*self.mapScale + self.ui.mapOrigin_y) for b in icons]
        try:
            self.ui.changeMap(info)
        except FileNotFoundError as e:
            self.m2t_log(f"Error: {e}")
            return
        for button, wx, wy in points:
            self.World2Map(wx, wy)
            button.move(int(self.transMap_x), int(self.transMap_y))
        self.mapScale = self.ui.mapResolution
        self.mapWidth = self.ui.viewer_mapWidth
        self.mapHeight= self.ui.viewer_mapHeight

        self.World2Map(self.odom_x, self.odom_y)
        self.slamMap_x = self.transMap_x
        self.slamMap_y = self.transMap_y
        self.update_info()
        QTimer.singleShot(0, self.ui.viewerMap_findCar_button.click)   # 等捲動範圍更新後再移到機器人

        self.m2t_log(f"Get map: {info['address']} ({info['lat']:.6f}, {info['lon']:.6f}) "
                     f"寬 {info['width_m']:g} m, {self.ui.mapResolution:.3f} m/px")
        try:
            map_capture.save_current(info)
        except OSError as e:
            self.m2t_log(f"Error: 地圖已顯示，但無法設為預設 ({e})")

    def callback_landmarks(self, msg):
        self.ui.viewer_slamView.setPoints(point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True))

    def callback_slamPose(self, msg):
        pose = msg.pose.pose
        yaw  = -quaternion_to_yaw(pose.orientation)   # quaternion_to_yaw 回傳順時針為正，這裡要逆時針為正
        self.ui.viewer_slamView.setPose(pose.position.x, pose.position.y, yaw,
                                        msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9)

    def update_info(self):
        # map
        self.ui.movingButton(self.ui.robot_p[0], self.slamMap_x, self.slamMap_y, NormalDeg(RTOD(self.odom_a)),
                             self.odom_motion.motion)


        # car_info
        self.ui.infoCmd_value.setText(self.cur_command)   # API-Job 任務名稱 (Remote、Dock、Path follow … etc)
        self.ui.infoName_value.setText(self.cur_name)     # API-Job 所夾帶的任務名稱，由使用者產生。
        self.ui.infoStatus_value.setText(self.cur_status) # 機器目前狀態，任務期間為執行的行為 (Remote、Dock、Path follow … etc)，任務結束則為停止 (Stop)。
        self.ui.infoInfo_value.setText(self.cur_info)     # 機器目前訊息，任務期間為當下狀態，如：遭遇障礙物、轉向、暫停…等。任務結束則為成功與否 (Success or etc)。

        self.ui.infoMouse_pos.setText(Pos2Str(self.mouse_x,self.mouse_y, -10))
        self.ui.infoMouse_map.setText(Map2Str(self.mouseMap_x,self.mouseMap_y))
        self.ui.infoSLAM_pos.setText(Pos2Str(self.slam_x, self.slam_y, self.slam_a))
        self.ui.infoSLAM_map.setText(Map2Str(self.slamMap_x, self.slamMap_y))
        self.ui.infoOdom_pos.setText(Pos2Str(self.odom_x,self.odom_y,self.odom_a))
        self.ui.infoOdom_speed.setText(Speed2Str(self.cur_drive_linear, self.cur_drive_angular))

    def update_icon(self):
        for button in [self.ui.remoteControl_upLeft,    self.ui.remoteControl_upRight,    self.ui.remoteControl_up,
                       self.ui.remoteControl_wheelLeft, self.ui.remoteControl_wheelRight, self.ui.remoteControl_stop,
                       self.ui.remoteControl_downLeft,  self.ui.remoteControl_downRight,  self.ui.remoteControl_down]:
            if self.ui.remoteControl_stop    ==button and self.cur_drive_linear ==0.0 and self.cur_drive_angular==0.0:
                button.setProperty("state", "danger")
            elif(self.ui.remoteControl_up        ==button and self.cur_drive_linear > 0.0 and self.cur_drive_angular==0.0) or\
                (self.ui.remoteControl_upLeft    ==button and self.cur_drive_linear > 0.0 and self.cur_drive_angular> 0.0) or\
                (self.ui.remoteControl_upRight   ==button and self.cur_drive_linear > 0.0 and self.cur_drive_angular< 0.0) or\
                (self.ui.remoteControl_wheelLeft ==button and self.cur_drive_linear ==0.0 and self.cur_drive_angular> 0.0) or\
                (self.ui.remoteControl_wheelRight==button and self.cur_drive_linear ==0.0 and self.cur_drive_angular< 0.0) or\
                (self.ui.remoteControl_down      ==button and self.cur_drive_linear < 0.0 and self.cur_drive_angular==0.0) or\
                (self.ui.remoteControl_downLeft  ==button and self.cur_drive_linear < 0.0 and self.cur_drive_angular> 0.0) or\
                (self.ui.remoteControl_downRight ==button and self.cur_drive_linear < 0.0 and self.cur_drive_angular< 0.0):
                self.check_speed(button)
            else:
                button.setProperty("state", "off")
            self.ui.toggleButtonStyle(button)

    def update_path(self, button):
        mx = button.x()
        my =-button.y()+ self.mapHeight
        px = round((mx * self.mapScale) + self.ui.mapOrigin_x, 2)
        py = round((my * self.mapScale) + self.ui.mapOrigin_y, 2)
        self.World2Map(px, py)
        button.move(int(self.transMap_x), int(self.transMap_y))

    def check_speed(self, button):        
        button_state = "off"

        if   abs(self.cur_drive_linear) >= self.cfg_maximum_linear or  abs(self.cur_drive_angular)>= self.cfg_maximum_angular:
            button_state = "safe"
        elif abs(self.cur_drive_linear) >= self.cfg_warning_linear: # or  abs(self.cur_drive_angular)>= self.cfg_warning_angular:
            button_state = "normal"
        elif abs(self.cur_drive_linear) <= self.cfg_warning_linear  and abs(self.cur_drive_linear) >  self.cfg_danger_linear:
            button_state = "warning"
        elif abs(self.cur_drive_angular)<= self.cfg_warning_angular and abs(self.cur_drive_angular)>  self.cfg_danger_angular:
            button_state = "warning"
        elif abs(self.cur_drive_linear) <= self.cfg_warning_linear  and abs(self.cur_drive_linear) >= 0.0:
            button_state = "danger"
        elif abs(self.cur_drive_angular)<= self.cfg_warning_angular and abs(self.cur_drive_angular)>= 0.0:
            button_state = "danger"

        button.setProperty("state", button_state)

    # ------------------------------------------------------------------
    # Behaviors: the GUI sends a Task to msi_robot_behavior/algorithm_task (TASK_ACTION_NAME):
    #   Set target  -> "move_to"     -> behavior_move_to_target
    #   Assign path -> "path_follow" -> behavior_path_follow
    # The GUI only keeps the target queue (map icons) and follows the action feedback.
    # ------------------------------------------------------------------
    def m2t_log(self, text):
        current_time = QTime.currentTime().toString("hh:mm:ss")
        self.ui.system_log_browser.append(f"[{current_time}]:{text}")

    def m2t_server_ready(self):
        if self.m2t_client.server_is_ready():
            return True
        self.m2t_log(f"Error: algorithm_task 未啟動 ({TASK_ACTION_NAME})，請執行 ros2 launch msi_robot_behavior behavior.launch.py")
        return False

    def send_m2t_goal(self):
        """Send the route from the current target (target_i) to the last one (target_n)."""
        limit = self.ui.getLimitTarget()
        slot  = self.target_i
        slots = [slot]
        while slot != self.target_n and len(slots) < limit:
            slot = (slot + 1) % limit
            slots.append(slot)

        points = [self.icon_world(self.ui.target_p[s]) for s in slots]
        self.send_task_goal("move_to", points, slots)

    def icon_world(self, button):
        """World (x, y) of a target/assign icon. The point is the icon centre; for a normal
        ICON_SIZE icon this equals its top-left in map units (mouse position - ICON_SIZE/2)."""
        self.Map2World(button.x() + (button.width() - ICON_SIZE)/2,
                       button.y() + (button.height() - ICON_SIZE)/2, True)
        return self.transPos_x, self.transPos_y

    def send_task_goal(self, task_name, points, slots):
        """Send a Task to algorithm_task. points: world (x, y) list, slots: target_p index of each point."""
        goal = Task.Goal()
        goal.task = task_name
        goal.targets = [Point(x=float(x), y=float(y), z=0.0) for x, y in points]
        goal.drive_mode   = str(self.ui.remoteControl_node_button.property("state"))
        goal.max_linear   = float(self.cfg_maximum_linear)
        goal.max_angular  = float(self.cfg_maximum_angular)
        goal.min_linear   = float(self.cfg_danger_linear)
        goal.kp_steering  = float(self.kp_steering)
        goal.tolerance    = float(self.dist_tolerance)
        goal.acceleration = float(self.acc_drive_linear)
        goal.lookahead    = 0.0   # path_follow: use the behavior's parameter

        self.m2t_seq  += 1
        seq            = self.m2t_seq
        self.m2t_slots = slots
        future = self.m2t_client.send_goal_async(goal, feedback_callback=lambda fb, seq=seq: self.m2t_feedback(seq, fb))
        future.add_done_callback(lambda f, seq=seq: self.m2t_goal_response(seq, f))
        self.m2t_log(f"{self.m2t_mode} -> algorithm_task: {task_name}, {len(slots)} point(s), mode={goal.drive_mode}")

    def cancel_m2t_goal(self):
        self.m2t_seq += 1   # ignore callbacks of the old goal
        if self.m2t_goal_handle is not None:
            self.m2t_goal_handle.cancel_goal_async()
            self.m2t_goal_handle = None

    def m2t_goal_response(self, seq, future):
        goal_handle = future.result()
        if seq != self.m2t_seq:
            # canceled (or replaced) before the server answered
            if goal_handle.accepted:
                goal_handle.cancel_goal_async()
            return
        if not goal_handle.accepted:
            self.m2t_log(f"Error: {self.m2t_mode} task rejected by algorithm_task")
            self.m2t_finish()
            return
        self.m2t_goal_handle = goal_handle
        goal_handle.get_result_async().add_done_callback(lambda f, seq=seq: self.m2t_result(seq, f))

    def m2t_advance_to(self, slot):
        """Move target_i forward (icons/label) until it points to slot."""
        guard = self.ui.getLimitTarget()
        while self.target_i != slot and guard > 0:
            self.m2t_log(f"抵達節點: ({self.target_x}, {self.target_y})")
            self.get_goal()
            self.m2t_log(f"前往下一個目標 -> ({self.target_x}, {self.target_y})")
            guard -= 1

    def m2t_feedback(self, seq, feedback_msg):
        if seq != self.m2t_seq or not self.is_active:
            return
        fb = feedback_msg.feedback
        self.ui.infoR2G_value.setText(str(round(fb.distance, 2)))
        self.cur_drive_linear  = round(fb.linear, 2)
        self.cur_drive_angular = round(fb.angular, 2)
        self.cur_drive_lateral  = 0.0    # behavior 送出的 cmd_vel 沒有平移與升降
        self.cur_drive_vertical = 0.0
        if 0 <= fb.current_index < len(self.m2t_slots):
            self.m2t_advance_to(self.m2t_slots[fb.current_index])

    def m2t_result(self, seq, future):
        if seq != self.m2t_seq:
            return
        response = future.result()
        self.m2t_goal_handle = None
        if response.status == GoalStatus.STATUS_SUCCEEDED:
            if self.m2t_slots:
                self.m2t_advance_to(self.m2t_slots[-1])
            self.m2t_log(f"抵達節點: ({self.target_x}, {self.target_y})")
            self.m2t_log("所有行程結束！")
        elif response.status == GoalStatus.STATUS_CANCELED:
            self.m2t_log(f"{self.m2t_mode} canceled")
        else:
            self.m2t_log(f"{self.m2t_mode} aborted: {response.result.message}")
        self.m2t_finish()

    def m2t_finish(self):
        self.is_active = False
        self.cur_drive_linear  = 0.0
        self.cur_drive_angular = 0.0

    def frame_visible(self, frame):
        if frame.isVisible():
            frame.hide()
        else:
            frame.show()

    def menubar_event(self, keycode):

        if keycode=="view_ctrl":
            self.frame_visible(self.ui.setting_largeframe)
        elif keycode=="view_info":
            self.frame_visible(self.ui.robot_info_frame)
        elif keycode=="view_map":
            self.frame_visible(self.ui.viewer_map_large_frame)
        elif keycode=="view_sensor":
            self.frame_visible(self.ui.viewer_sensor_large_frame)
        elif keycode=="view_cmd":
            self.frame_visible(self.ui.sensorTest_large_frame)
            self.frame_visible(self.ui.command_panel)   # Behavior 或 SLAM
        elif keycode=="map_info":
            self.ui.menu_info_button.click()
        elif keycode=="gui_info":
            self.ui.menu_help_button.click()

    # use button link!
    def keyboard_event(self, keycode):
        keyboard_mode = self.ui.remoteControl_byKB_button.property("state")
        maptest_mode  = self.ui.menu_map_button.property("state")

        if keyboard_mode != "true":
            return
        # direct button
        elif keycode=="16777235":
            self.ui.remoteControl_up.click()
        elif keycode=="16777234":
            self.ui.remoteControl_wheelLeft.click()
        elif keycode=="16777236":
            self.ui.remoteControl_wheelRight.click()
        elif keycode=="16777237":
            self.ui.remoteControl_down.click()
        # number pad
        elif keycode=="56":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map8")
            else:
                self.ui.remoteControl_up.click()
        elif keycode=="55":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map7")
            else:
                self.ui.remoteControl_upLeft.click()
        elif keycode=="57":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map9")
            else:
                self.ui.remoteControl_upRight.click()
        elif keycode=="52":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map4")
            else:
                self.ui.remoteControl_wheelLeft.click()
        elif keycode=="54":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map6")
            else:
                self.ui.remoteControl_wheelRight.click()
        elif keycode=="49":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map1")
            else:
                self.ui.remoteControl_downLeft.click()
        elif keycode=="50":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map2")
            else:
                self.ui.remoteControl_down.click()
        elif keycode=="51":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map3")
            else:
                self.ui.remoteControl_downRight.click()
        elif keycode=="53":
            if maptest_mode == "true":
                self.viewer_mapFind(self.ui.viewerMap_findTarget_button, "map5")
            else:
                self.ui.remoteControl_stop.click()
        elif keycode=="32" or keycode=="48":
            self.ui.remoteControl_stop.click()
        elif keycode=="16777220" or keycode=="16777221":
            self.ui.moveToTarget_set_button.click()
        elif keycode=="16777220" or keycode=="16777221":
            self.ui.moveToTarget_set_button.click()
        elif keycode=="61" or keycode=="43":
            self.ui.viewerMap_zoomIn_button.click()
        elif keycode=="45":
            self.ui.viewerMap_zoomOut_button.click()

        elif keycode=="68": # D
            self.ui.viewer_status.setStyleSheet("background-color: rgb(255,   0,  0);")
            self.ui.viewer_status.setText("Danger")
            self.ui.viewer_status.show()
        elif keycode=="87": # W
            self.ui.viewer_status.setStyleSheet("background-color: rgb(255, 153, 28);")
            self.ui.viewer_status.setText("Warning")
            self.ui.viewer_status.show()
        elif keycode=="81": # Q
            self.ui.viewer_status.hide()
        elif keycode=="77": # M
            self.ui.viewerMap_findMouse_button.click()
        elif keycode=="70": # F
            self.ui.viewerMap_findCar_button.click()
        elif keycode=="84": # T
            self.ui.viewerMap_findTarget_button.click()
        elif keycode=="16777216": # ESC
            self.ui.activation_reset_button.click()
        # else:
        #     print(keycode)

    def mouse_event(self, mousecode):
        self.mouseMap_x=mousecode.x()-self.ui.target_p[0].width() /2
        self.mouseMap_y=mousecode.y()-self.ui.target_p[0].height()/2
        if self.mouseMap_x<0:
            self.mouseMap_x=0
        if self.mouseMap_y<0:
            self.mouseMap_y=0
        self.mouseMap_x = round(self.mouseMap_x, 0)
        self.mouseMap_y = round(self.mouseMap_y, 0)
        self.Map2World(self.mouseMap_x,self.mouseMap_y, True) # no inverse
        self.mouse_x = self.transPos_x
        self.mouse_y = self.transPos_y

        if mousecode.button()==1:
            tempIdx=self.assign_i
            if self.assign_i < 0:
                mapStart_x=self.slamMap_x
                mapStart_y=self.slamMap_y
            else:
                mapStart_x=self.ui.assign_p[self.assign_i].x()
                mapStart_y=self.ui.assign_p[self.assign_i].y()
            self.draw_path_line(mapStart_x, mapStart_y, self.mouseMap_x, self.mouseMap_y)
            self.show_assign("add", self.mouseMap_x, self.mouseMap_y)
            distance = DistanceP2P(mapStart_x, mapStart_y, self.mouseMap_x, self.mouseMap_y) # distance unit::grid
            current_time = QTime.currentTime().toString("hh:mm:ss")
            self.ui.system_log_browser.append(f"[{current_time}]:From[{tempIdx}]:[{mapStart_x}, {mapStart_y}] to [{self.assign_i+1}]:[{self.mouseMap_x}, {self.mouseMap_y}] Distance: {round(distance*self.ui.mapResolution,1)} m")
        elif mousecode.button()==2:
            self.show_assign("add", self.mouseMap_x, self.mouseMap_y)
            current_time = QTime.currentTime().toString("hh:mm:ss")
            self.ui.system_log_browser.append(f"[{current_time}]: Set[{self.assign_i+1}]:({self.mouse_x}, {self.mouse_y}) [{self.mouseMap_x},{self.mouseMap_y}]")

    # 直綫方程 y=kx+b
    # Bresenham's Algorithm
    def draw_path_line(self, mapS_x, mapS_y, mapE_x, mapE_y):

        dx  =  abs(mapE_x - mapS_x)
        sx  = 1 if mapS_x < mapE_x else -1
        dy  = -abs(mapE_y - mapS_y)
        sy  = 1 if mapS_y < mapE_y else -1
        mapNow_x =mapShift_x=mapS_x
        mapNow_y =mapShift_y=mapS_y
        pathScale=10

        err = dx+dy
        e2  = err 

        distance = DistanceP2P(mapS_x, mapS_y, mapE_x, mapE_y) # distance unit::grid
        print("From:",Map2Str(mapS_x, mapS_y)," ->",Map2Str(mapE_x, mapE_y), "Dist: ", Double2Str(distance*self.ui.mapResolution), " m")

        # Map cell : empty = -1, unknown = 0, occupied = +1

        while(True):
            outrange_x = (mapNow_x < 0 or mapNow_x >= self.ui.viewer_mapWidth)  # outride_x
            outrange_y = (mapNow_y < 0 or mapNow_y >= self.ui.viewer_mapHeight) # outride_y

            tmpDist    = DistanceP2P(mapS_x,     mapS_y,     mapNow_x, mapNow_y) # distance unit::grid
            tmpGoal    = DistanceP2P(mapE_x,     mapE_y,     mapNow_x, mapNow_y) # distance unit::grid
            shiftDist  = DistanceP2P(mapShift_x, mapShift_y, mapNow_x, mapNow_y) # distance unit::grid

            if(  (mapNow_x == mapE_x and mapNow_y == mapE_y)\
              or (outrange_x or outrange_y)\
              or (tmpDist > distance)):
                break;
        
            if(shiftDist >= pathScale and tmpGoal >= pathScale):
                self.show_assign("add_small", mapNow_x, mapNow_y)
                mapShift_x = mapNow_x
                mapShift_y = mapNow_y

            e2 = 2*err;
            if e2 >= dy: 
                err += dy
                mapNow_x += sx # e_xy+e_x > 0
            if e2 <= dx: 
                err += dx
                mapNow_y += sy # e_xy+e_y < 0
  

    def activate_all_wheels(self):
        global_state = self.ui.activation_power_button.property("state")
        
        new_state = "true" if global_state == "false" else "false"
        
        self.ui.activation_power_button.setProperty("state", new_state)
        self.ui.toggleButtonStyle(self.ui.activation_power_button)

        for button in [self.ui.wheel_control_FL_icon_button, self.ui.wheel_control_FR_icon_button, 
                       self.ui.wheel_control_RL_icon_button, self.ui.wheel_control_RR_icon_button]:
            button.setProperty("state", new_state)
            self.ui.toggleButtonStyle(button)

        self.publish_wheel_states()

    def nav3_function(self, button):
        tmpStr = String()
        current_time = QTime.currentTime().toString("hh:mm:ss")
        if button==self.ui.menu_help_button:
            self.ui.system_log_browser.append(f"[{current_time}]:GUI_Ver.{GUI_VERISON}")
        elif button==self.ui.menu_info_button:
            print("--- Nav3 information ---")
            self.ui.system_log_browser.append(f"[{current_time}]:MapInfo")
            tmpStr.data   ="   map_resolution  :"+str(self.ui.mapResolution)+",a zoom:"+str(self.ui.mapZoom)
            print(tmpStr.data)
            self.ui.system_log_browser.append(f"[{current_time}]:{tmpStr.data}")
            print(Size2Str("   map_orgin     ", self.ui.mapOrigin_x, self.ui.mapOrigin_y))
            print(Size2Str("   map_size      ", self.ui.viewer_mapWidth, self.ui.viewer_mapHeight))
            print(Size2Str("   max_offset    ", self.ui.offset_mapWidth, self.ui.offset_mapHeight))

            print(Size2Str("   max_scroll    ", self.ui.scrollArea.verticalScrollBar().maximum(),  self.ui.scrollArea.horizontalScrollBar().maximum()))
            print(Size2Str("   now_scroll    ", self.ui.scrollArea.verticalScrollBar().value(), self.ui.scrollArea.horizontalScrollBar().value()))
            print("--- ---")


    def activate_robot(self, button):
        current_state = button.property("state")
        # Toggle the current state and update the button appearance

        if current_state == "true":
            activation_state = True
        else:
            activation_state = False
        
        msg = BridgeBoolMultiArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ['is_robot2_activation']
        msg.bool_values = [activation_state]  # Make sure it's a list
        
        # Log the action to the system log browser
        self.ui.system_log_browser.append(f"robot2 activation set to {'Activated' if activation_state else 'Deactivated'}")

    def activate_loadFile(self, button):
        #filePath , filterType = QtWidgets.QFileDialog.getOpenFileNames()  # 選擇檔案對話視窗
        #print(filePath , filterType)
        # Log the action to the system log browser
        current_time = QTime.currentTime().toString("hh:mm:ss")
        self.ui.system_log_browser.append(f"[{current_time}]:loadSet")

    def viewer_mapFind(self, button, name):
        if self.ui.isSlamMap():   # 原本的地圖被蓋住，不要捲動它
            if name=="car":
                self.ui.viewer_slamView.centerRobot()
            return

        if name=="car":
            dx = self.odom_x
            dy = self.odom_y
        elif name=="mouse":
            dx = self.mouse_x
            dy = self.mouse_y
        elif name=="target":
            dx = self.target_x
            dy = self.target_y
            if not self.is_active:
                self.show_target("off")
        elif name=="map1":
            self.Map2World( 0, 0)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map2":
            self.Map2World( self.ui.viewer_mapWidth/2, 0)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map3":
            self.Map2World( self.ui.viewer_mapWidth,   0)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map4":
            self.Map2World( 0, self.ui.viewer_mapHeight/2)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map5":
            self.Map2World( self.ui.viewer_mapWidth/2, self.ui.viewer_mapHeight/2)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map6":
            self.Map2World( self.ui.viewer_mapWidth, self.ui.viewer_mapHeight/2)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map7":
            self.Map2World( 0, self.ui.viewer_mapHeight)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map8":
            self.Map2World( self.ui.viewer_mapWidth/2, self.ui.viewer_mapHeight)
            dx = self.transPos_x
            dy = self.transPos_y
        elif name=="map9":
            self.Map2World( self.ui.viewer_mapWidth,   self.ui.viewer_mapHeight)
            dx = self.transPos_x
            dy = self.transPos_y
        else:
            current_time = QTime.currentTime().toString("hh:mm:ss")
            self.ui.system_log_browser.append(f"[{current_time}]:search-error input")
            return    

        self.World2Map(dx,dy)
        mx=self.ui.scrollArea.verticalScrollBar().maximum()
        my=self.ui.scrollArea.horizontalScrollBar().maximum() # 水平

        sx=(self.transMap_x/self.ui.viewer_mapWidth) *my
        sy=(self.transMap_y/self.ui.viewer_mapHeight)*mx

        if name=="centerScroll":
            dx = mx/2
            dy = my/2
        if name=="centerInverse":
            dx = my/2
            dy = mx/2

        self.ui.scrollArea.verticalScrollBar().setValue(int(sy))
        self.ui.scrollArea.horizontalScrollBar().setValue(int(sx)) # 水平

        current_time = QTime.currentTime().toString("hh:mm:ss")
        self.ui.system_log_browser.append(f"[{current_time}]:search-{name} ({dx},{dy}) [{self.transMap_x},{self.transMap_y}] - zoom:{self.ui.mapZoom}")



    # Calibrate
    def stop_segment_command(self):
        print("Button clicked!")  # Debugging line
        msg = String()
        msg.data = "segment_stop"
        self.segment_stop_publisher.publish(msg)
        self.ui.system_log_browser.append("Published: segment_stop")

    # System Log

    def log_callback(self, msg):
        """Callback for ROS2 log messages."""
        self.log_signal.emit(msg.data)

    def display_log_message(self, message):
        """Display log messages in the text browser."""
        self.ui.system_log_browser.append(message)
        self.ui.system_log_browser.verticalScrollBar().setValue(self.ui.system_log_browser.verticalScrollBar().maximum())

    def spin_ros(self):
        rclpy.spin_once(self, timeout_sec=0.1)
        # spin_once 一次只處理一則訊息；把其他 topic 已到的訊息也處理掉，
        # 否則加上雷射後鏡頭、odom 的更新會變慢
        for _ in range(9):
            rclpy.spin_once(self, timeout_sec=0)

    def show_log(self, msg):
        current_time = QTime.currentTime().toString("hh:mm:ss")
        self.ui.system_log_browser.append(f"[{current_time}]:{msg}")

    # robot2 Control
    def robot2_command(self, button, command):
        current_state = button.property("state")
        msg = String()

        if current_state == "true":
            msg.data = "commandTest"
        else:
            msg.data = "stop"

        self.robot2_command_publisher.publish(msg)
        self.ui.system_log_browser.append(f"robot2 command : {msg.data}")

    def command_remote(self, button, command):
        command_mode = self.ui.remoteControl_byUI_button.property("state")
        # get acc value
        try:
            self.cur_command= "Remote"
            self.cur_name   =  self.Cmd2Str()
            self.acc_drive_linear  = float(self.ui.remoteControl_accLvValue.toPlainText().strip())
            self.acc_drive_angular = float(self.ui.remoteControl_accAvValue.toPlainText().strip())
            self.inc_drive_linear  = float(self.ui.remoteControl_incLvValue.toPlainText().strip())
            self.inc_drive_angular = float(self.ui.remoteControl_incAvValue.toPlainText().strip())
        except ValueError:
            self.acc_drive_linear  = 1.0
            self.acc_drive_angular = DTOR(1.0)
            self.inc_drive_linear  = 0.1
            self.inc_drive_angular = DTOR(1.0)
            current_time = QTime.currentTime().toString("hh:mm:ss")
            self.ui.system_log_browser.append("[{current_time}]:Error: Invalid acc or inc value")


        if command == "upward":
            self.cur_drive_linear += self.inc_drive_linear
        elif command == "up_left":
            self.cur_drive_linear += self.inc_drive_linear
            self.cur_drive_angular+= self.inc_drive_angular
        elif command == "up_right":
            self.cur_drive_linear += self.inc_drive_linear
            self.cur_drive_angular-= self.inc_drive_angular
        elif command == "wheel_left":
            self.cur_drive_angular+= self.inc_drive_angular
        elif command == "wheel_right":
            self.cur_drive_angular-= self.inc_drive_angular
        elif command == "downward":
            self.cur_drive_linear -= self.inc_drive_linear
        elif command == "down_left":
            self.cur_drive_linear -= self.inc_drive_linear
            self.cur_drive_angular+= self.inc_drive_angular
        elif command == "down_right":
            self.cur_drive_linear -= self.inc_drive_linear
            self.cur_drive_angular-= self.inc_drive_angular
        else:
            self.stop_drive()

        if command_mode == "true": # ctrl by UI
            self.chassis_control() # 直接控制ros2節點
        # 發送命令給機器
        else:
            new_state = "true" if global_state == "false" else "false"

            current_state = button.property("state")
            msg = String()
            
            if current_state == "true":
                msg.data = command
            else:
                msg.data = "stop"
            self.robot1_command_publisher.publish(msg)

        current_time = QTime.currentTime().toString("hh:mm:ss")
        cur_av_degree= round(self.cur_drive_angular,1)
        self.ui.system_log_browser.append(f"[{current_time}]:lv:{self.cur_drive_linear} av:{self.cur_drive_angular} ({cur_av_degree})")

    def stop_drive(self):
        """速度歸零並取消進行中的任務 (不送出 cmd_vel)。"""
        self.cur_drive_lateral  = 0.0
        self.cur_drive_vertical = 0.0
        self.cur_drive_linear  = 0.0
        self.cur_drive_angular = 0.0
        self.is_active = False
        self.cancel_m2t_goal()   # stop the C++ MoveTo behavior
        self.ui.moveToTarget_label.setText("Move to target")

        for i in range(0, self.ui.getLimitTarget()):
            self.ui.target_p[i].hide()
            
        self.target_i = -1
        self.target_n = -1

    # Drone：雙九宮格操作視窗
    def show_drone_panel(self):
        """Drone 按鈕：開啟操作視窗，再按一次則關閉。"""
        if self.drone_panel is None:
            self.drone_panel = DronePanel(self)
            self.drone_panel.moved.connect(self.drone_move)
            self.drone_panel.stopped.connect(self.drone_stop)
            self.drone_panel.closed.connect(self.drone_panel_closed)
            # 放在按鈕右側，不遮住左邊的控制面板
            dlg, btn = self.drone_panel, self.ui.moveToTarget_drone_button
            dlg.adjustSize()
            pos = btn.mapToGlobal(QtCore.QPoint(btn.width() + 15, 0))
            screen = QApplication.desktop().availableGeometry(btn)
            pos.setX(max(screen.left(), min(pos.x(), screen.right() - dlg.width())))
            pos.setY(max(screen.top(), min(pos.y(), screen.bottom() - dlg.height())))
            dlg.move(pos)
        elif self.drone_panel.isVisible():
            self.drone_panel.hide()
            return
        self.drone_panel.show()
        self.drone_panel.raise_()
        self.drone_panel.activateWindow()

    def drone_move(self, forward, left, up, turn):
        """每按一次增加一格速度，增量與 Remote control 共用 Inc 的 lv / av。"""
        try:
            inc_lv = float(self.ui.remoteControl_incLvValue.toPlainText().strip())
            inc_av = float(self.ui.remoteControl_incAvValue.toPlainText().strip())
        except ValueError:
            self.show_log("Error: Invalid inc value")
            return

        def step(value, direction, inc, limit):
            return round(max(-limit, min(limit, value + direction * inc)), 2)

        self.cur_command = "Remote"
        self.cur_name    = self.Cmd2Str()
        self.cur_drive_linear   = step(self.cur_drive_linear,   forward, inc_lv, DRONE_LIMIT_HORIZONTAL)
        self.cur_drive_lateral  = step(self.cur_drive_lateral,  left,    inc_lv, DRONE_LIMIT_HORIZONTAL)
        self.cur_drive_vertical = step(self.cur_drive_vertical, up,      inc_lv, DRONE_LIMIT_VERTICAL)
        self.cur_drive_angular  = step(self.cur_drive_angular,  turn,    inc_av, DRONE_LIMIT_TURN)
        self.drone_publish()

    def drone_stop(self):
        self.stop_drive()
        self.drone_publish()

    def drone_panel_closed(self):
        # 關閉視窗後沒有按鍵可以停止升降與平移，所以先停下來
        if self.cur_drive_lateral != 0.0 or self.cur_drive_vertical != 0.0:
            self.drone_stop()

    def drone_publish(self):
        self.subCtrl_TeleopTwist()     # 無人機一律使用 cmd_vel，不受 A/T 按鈕影響
        self.show_log(f"drone x:{self.cur_drive_linear} y:{self.cur_drive_lateral} "
                      f"z:{self.cur_drive_vertical} av:{self.cur_drive_angular}")

    def update_drone_panel(self):
        if self.drone_panel is not None and self.drone_panel.isVisible():
            self.drone_panel.showSpeed(self.cur_drive_linear, self.cur_drive_lateral,
                                       self.cur_drive_vertical, self.cur_drive_angular)

    # 直接控制ros2節點
    def chassis_control(self):
        command_mode = self.ui.remoteControl_node_button.property("state")

        if command_mode=="Ackermann":
            self.subCtrl_Ackermann()
        else:
            self.subCtrl_TeleopTwist()


    def subCtrl_Ackermann(self):
        msg = AckermannDriveStamped()
        # Zero acceleration means change speed as quickly as
        # possible. Positive acceleration indicates a desired absolute
        # magnitude; that includes deceleration.
        #float32 speed                   # desired forward speed (m/s)
        #float32 acceleration            # desired acceleration (m/s^2)
        #float32 jerk                    # desired jerk (m/s^3)
        #float32 steering_angle          # desired virtual angle (radians)
        #float32 steering_angle_velocity # desired rate of change (radians/s)

        # Only command ackermann drive robot using speed and steering angle
        msg.header.frame_id = "ackermann"
        msg.header.stamp = self.get_clock().now().to_msg()

        self.cur_drive_linear =round(self.cur_drive_linear, 2)
        self.cur_drive_angular=round(self.cur_drive_angular,2)

        msg.drive.speed          = self.cur_drive_linear
        msg.drive.acceleration   = self.acc_drive_linear      
        msg.drive.steering_angle = self.cur_drive_angular

        self.ackermann_publisher.publish(msg)

    def subCtrl_TeleopTwist(self):
        # msg = TwistMsg()
        # msg.header.frame_id = "teleop"
        # msg.header.stamp = self.get_clock().now().to_msg()

        self.cur_drive_linear =round(self.cur_drive_linear, 2)
        self.cur_drive_angular=round(self.cur_drive_angular,2)

        twist = Twist()
        twist.linear.x  = self.cur_drive_linear
        twist.linear.y  = self.cur_drive_lateral
        twist.linear.z  = self.cur_drive_vertical
        twist.angular.x = 0.0;
        twist.angular.y = 0.0;
        twist.angular.z = self.cur_drive_angular

        self.teleopTwist_publisher.publish(twist)


        # # Copy state into twist message.
        # msg.linear.x = self.x * self.speed
        # msg.linear.y = self.y * self.speed
        # msg.linear.z = self.z * self.speed
        # msg.angular.x = 0
        # msg.angular.y = 0
        # msg.angular.z = self.th * self.turn



        # Publish.
        #self.teleopTwist_publisher.publish(msg)

        # # Publish stop message when thread exits.
        # twist.linear.x = 0
        # twist.linear.y = 0
        # twist.linear.z = 0
        # twist.angular.x = 0
        # twist.angular.y = 0
        # twist.angular.z = 0
        # self.publisher.publish(msg)

    # Mode
    def stand_mode(self):
        msg = String()
        msg.data = "stand"
        self.robot1_command_publisher.publish(msg)
        #self.ui.system_log_browser.append("stand")

    def default_mode(self):
        msg = String()
        msg.data = "default"
        self.robot1_command_publisher.publish(msg)
        #self.ui.system_log_browser.append("default")

    def land_mode(self):
        msg = String()
        msg.data = "land"
        self.robot1_command_publisher.publish(msg)
        #self.ui.system_log_browser.append("land")

    def posture_A_mode(self):
        msg = String()
        msg.data = "sequence_first"
        self.robot1_command_publisher.publish(msg)
        #self.ui.system_log_browser.append("posture1")
        
    def posture_B_mode(self):
        msg = String()
        msg.data = "sequence_second"
        self.robot1_command_publisher.publish(msg)
        #self.ui.system_log_browser.append("posture2")

    def add_goal(self, map_x, map_y, icon_w, icon_h):
        self.target_n  += 1
        if(self.target_n>=self.ui.getLimitTarget()):
            self.target_n=0

        self.ui.target_p[self.target_n].setProperty("state", "off")
        self.ui.toggleButtonStyle(self.ui.target_p[self.target_n])
        self.ui.target_p[self.target_n].move(map_x, map_y)
        self.ui.target_p[self.target_n].resize(icon_w, icon_h)
        self.ui.target_p[self.target_n].show()

        current_time = QTime.currentTime().toString("hh:mm:ss")
        self.ui.system_log_browser.append(f"[{current_time}]:M2TCmd-add [{map_x},{map_y}] {self.target_i+1}/{self.target_n+1}")

    def get_goal(self):
        self.target_i  += 1
        if(self.target_i>=self.ui.getLimitTarget()):
            self.target_i=0

        self.target_x, self.target_y = self.icon_world(self.ui.target_p[self.target_i])

        self.cur_command= self.m2t_mode
        self.cur_name   = self.Cmd2Str()
        self.show_target("normal")
        self.ui.moveToTarget_label.setText(self.Target2Str())#_translate("MainWindow", "Move to target"))

    def show_target(self, state):
        self.World2Map(self.target_x, self.target_y)
        self.targetMap_x = self.transMap_x
        self.targetMap_y = self.transMap_y

        if self.target_i>0:
            self.ui.target_p[self.target_i-1].setProperty("state", "off")
            self.ui.toggleButtonStyle(self.ui.target_p[self.target_i-1])

        if self.target_i<0:
            self.ui.target_p[0].move(int(self.targetMap_x), int(self.targetMap_y))
            self.ui.target_p[0].setProperty("state", "error")
            self.ui.toggleButtonStyle(self.ui.target_p[0])
            self.ui.target_p[0].show()
        else:
            print(Map2Str(int(self.targetMap_x), int(self.targetMap_y)))
            icon = self.ui.target_p[self.target_i]   # keep the icon centred on the point (small path icons)
            icon.move(int(round(self.targetMap_x + (ICON_SIZE - icon.width())/2)),
                      int(round(self.targetMap_y + (ICON_SIZE - icon.height())/2)))

            print(Map2Str(self.ui.target_p[self.target_i].x(), self.ui.target_p[self.target_i].y()))
            self.ui.target_p[self.target_i].setProperty("state", state)
            self.ui.toggleButtonStyle(self.ui.target_p[self.target_i])
            self.ui.target_p[self.target_i].show()

    def show_assign(self, cmd="", map_x=-1, map_y=-1):
        if not self.is_active:
            tmpStr = String()
            tmpStr.data = "Assign - " + str(self.assign_i+1)
            self.ui.moveToTarget_label.setText(tmpStr.data)

        if cmd=="undo": # Undo（復原)
            if(self.assign_i>=0):
                self.ui.assign_p[self.assign_i].hide()
            self.assign_i -=1
        else:
            if self.assign_i< self.ui.getLimitTarget()-1:
                self.assign_i += 1
            if self.assign_n< self.assign_i:
                self.assign_n += 1
            if map_x>= 0 and map_y>=0:
                sw = 8 if cmd=="add_small" else 15
                sh = 8 if cmd=="add_small" else 15
                self.ui.assign_p[self.assign_i].resize( sw, sh)
                
                if cmd=="add_small":
                    self.ui.assign_p[self.assign_i].move(int(map_x+(sw/2)), int(map_y+(sh/2)))
                else:
                    self.ui.assign_p[self.assign_i].move(int(map_x), int(map_y))

        if self.assign_i>0:
            self.ui.assign_p[self.assign_i-1].setProperty("state", "off")
            self.ui.toggleButtonStyle(self.ui.assign_p[self.assign_i-1])

        self.ui.assign_p[self.assign_i].setProperty("state", "unset")
        self.ui.toggleButtonStyle(self.ui.assign_p[self.assign_i])
        self.ui.assign_p[self.assign_i].show()

    def set_m2t_command(self):
        if self.assign_i>=0:
            for i in range(0, self.assign_i+1):
                self.ui.toggleButtonInfo(self.ui.assign_p[i]) # show info
                self.add_goal(self.ui.assign_p[i].x(), self.ui.assign_p[i].y(), self.ui.assign_p[i].width(), self.ui.assign_p[i].height())
                self.ui.assign_p[i].hide()
        else:
            try:
                dx = float(self.ui.moveToTarget_dx_textedit.toPlainText().strip())
                dy = float(self.ui.moveToTarget_dy_textedit.toPlainText().strip())
            except ValueError:
                current_time = QTime.currentTime().toString("hh:mm:ss")
                self.ui.system_log_browser.append(f"[{current_time}]:Error: Invalid or incomplete input for dx, dy.")
                return
            self.World2Map(dx, dy)
            self.add_goal(self.transMap_x, self.transMap_y, 15, 15)

        self.assign_i = -1; # start from
        # [修改重點] 加入目標的邏輯
        if not self.m2t_server_ready(): # 目標已加入佇列，behavior 啟動後再按一次 Set target 即可出發
            return
        self.m2t_mode = "M2T"
        if not self.is_active: # 如果車子現在是閒置的，直接設定為當前目標並啟動
            self.is_active = True
            self.get_goal()
        # 交給 C++ behavior 執行；行進中加入新目標時，重送剩餘路線 (會取代執行中的 goal)
        self.send_m2t_goal()
        self.ui.moveToTarget_label.setText(self.Target2Str())#_translate("MainWindow", "Move to target"))

    def set_pf_command(self):
        """Assign path: send all assign_p points as one path to behavior_path_follow
        (Task "path_follow" via algorithm_task). The robot passes through every point
        without stopping and stops at the last one."""
        if self.assign_i < 0:
            self.m2t_log("Error: 尚未指定路徑，請先在地圖上點選路徑點")
            return
        if not self.m2t_server_ready(): # 路徑保留，behavior 啟動後再按一次 Assign path 即可出發
            return

        buttons = [self.ui.assign_p[i] for i in range(0, self.assign_i+1)]

        points = [self.icon_world(b) for b in buttons]   # world position of each path point

        # the path replaces the target queue (map icons show the progress, Stop clears them)
        for i in range(0, max(self.target_n, self.target_i)+1):
            self.ui.target_p[i].hide()
        self.target_i = -1
        self.target_n = -1
        for b in buttons:
            self.add_goal(b.x(), b.y(), b.width(), b.height())
            b.hide()
        self.assign_i = -1

        self.m2t_mode  = "PathFollow"
        self.is_active = True
        self.get_goal()
        self.send_task_goal("path_follow", points, list(range(len(points))))
        self.ui.moveToTarget_label.setText(self.Target2Str())

    def activate_command(self, button, command):
        current_state = button.property("state")
    
        if command == "reset":
            for i in range(0, self.assign_n+1):
                self.ui.assign_p[i].hide()
            self.assign_i=-1
        elif command == "undo": # Undo（復原)
            if(self.assign_i>=0):
                self.show_assign(command)
        elif command == "redo": # Redo（重做）
            if(self.assign_i< self.assign_n):
                self.show_assign(command)

        current_time = QTime.currentTime().toString("hh:mm:ss")
        self.ui.system_log_browser.append(f"[{current_time}]:ActCmd - {command}")

    def set_wheel_velocity(self):
        velocity = self.ui.wheel_control_velocity_textedit.toPlainText()
        try:
            # Update the velocity in the wheel_command object
            self.wheel_velocity_command = velocity
            self.ui.system_log_browser.append(f"Velocity set to: {velocity}")

        except ValueError as e:
            self.ui.system_log_browser.append(f"Error setting velocity: {str(e)}")
    #def wheel_forward

# class UITest(Node, QMainWindow):
#     def __init__(self):
#         super().__init__('ui_test')
#         QMainWindow.__init__(self)
#         QMainWindow.setWindowTitle("ggg")

def main(args=None):
    settings = saveTerminalSettings()

    # Ctrl+C / kill：由 Qt 正常結束 (會執行 app.exec_() 之後的取消任務)，
    # 不讓 rclpy 先關閉 ROS，否則 spin_ros 會一直報 context is not valid 且視窗關不掉
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    app = QApplication(sys.argv)
    signal.signal(signal.SIGINT,  lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())

    ui_controller = UIController()  

    def key(self):
        keycode = self.key()         # 取得該按鍵的 keycode
        print(str(keycode))
        ui_controller.keyboard_event(str(keycode))


    # def mousePress(self):
    #     print("ddk")
    #     # if event.button() == Qt.MouseButton.LeftButton:
    #     #     print(f"Left button pressed at {event.pos()}")
    #     # elif event.button() == Qt.MouseButton.RightButton:
    #     #     print(f"Right button pressed at {event.pos()}")
    #     # # Call base class method to ensure normal propagation
    #     # super().mousePressEvent(event)

    def mouse(self):
        ui_controller.mouse_event(self)

    ui_controller.keyPressEvent = key    
    ui_controller.show()

    def menu(button):
        ui_controller.menubar_event(button)

    # --- Setup Menu Bar ---
    # menubar = ui_controller.menuBar()
    
    # # Add a 'File' Menu
    # file_menu = menubar.addMenu('&File')

    # # Add an 'Exit' Action
    # exit_action = QtWidgets.QAction('&Exit', ui_controller)
    # exit_action.setShortcut('Ctrl+Q')
    # exit_action.setStatusTip('Exit application')
    # exit_action.triggered.connect(app.quit)
    
    # file_menu.addAction(exit_action)


    menubar = ui_controller.menuBar()#QtWidgets.QMenuBar(ui_controller)         # 建立 menubar

    menu_file = QtWidgets.QMenu('&File')        # 建立一個 File 選項 ( QMenu )
    action_open = QtWidgets.QAction('Open')    # 建立一個 Open 選項 ( QAction )
    action_load = QtWidgets.QAction('Load')
    action_save = QtWidgets.QAction('Save')
    
    action_quit = QtWidgets.QAction('Quit')    # 建立一個 Close 選項 ( QAction )
    action_quit.setShortcut('Ctrl+Q')
    action_quit.setStatusTip('Exit application')
    action_quit.triggered.connect(app.quit)

    menu_file.addAction(action_open)           # 將 Open 選項放入 File 選項裡
    menu_file.addAction(action_load)           # 將 Open 選項放入 File 選項裡
    menu_file.addAction(action_save)           # 將 Open 選項放入 File 選項裡
    menu_file.addSeparator()
    menu_file.addAction(action_quit)          # 將 Close 選項放入 File 選項裡

    menu_view = QtWidgets.QMenu('&View')
    action_showCtrl = QtWidgets.QAction('Show control panel')
    action_showCtrl.triggered.connect(lambda: menu("view_ctrl"))

    action_showInfo = QtWidgets.QAction('Show information')
    action_showInfo.triggered.connect(lambda: menu("view_info"))

    action_showMap = QtWidgets.QAction('Show map')
    action_showMap.triggered.connect(lambda: menu("view_map"))

    action_showSensor = QtWidgets.QAction('Show sensor')
    action_showSensor.triggered.connect(lambda: menu("view_sensor"))

    action_showCommand = QtWidgets.QAction('Show command')
    action_showCommand.triggered.connect(lambda: menu("view_cmd"))

    menu_view.addAction(action_showCtrl)
    menu_view.addAction(action_showInfo)
    menu_view.addAction(action_showMap)
    menu_view.addAction(action_showSensor)
    menu_view.addAction(action_showCommand)

    menu_help = QtWidgets.QMenu('&Help')
    action_mapInfo = QtWidgets.QAction('Map info')
    action_mapInfo.triggered.connect(lambda: menu("map_info"))

    action_guiInfo = QtWidgets.QAction('About Nav3')
    action_guiInfo.triggered.connect(lambda: menu("gui_info"))

    menu_help.addAction(action_mapInfo)
    menu_help.addSeparator()
    menu_help.addAction(action_guiInfo)


    menubar.addMenu(menu_file)            # 將 File 選項放入 menubar 裡
    menubar.addMenu(menu_view)
    menubar.addMenu(menu_help)

    menubar.resize(600, 24)
    menubar.move(0,0)
    menubar.show()

    exit_code = app.exec_()

    # stop the MoveTo behavior if the GUI is closed while moving
    if ui_controller.m2t_goal_handle is not None:
        ui_controller.cancel_m2t_goal()
        for _ in range(5):
            rclpy.spin_once(ui_controller, timeout_sec=0.05)

    rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
