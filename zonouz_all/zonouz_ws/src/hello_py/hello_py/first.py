import traceback
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class OffboardControl(Node):
    print(f"hi")
    def __init__(self):
        super().__init__('offboard_ctrl')


        self.publisher_ = self.create_publisher(String, 'topic1', 10)

        timer_period = 0.5
        timer1 = self.create_timer(timer_period, self.timer_callback)
        self.i = 0

    def timer_callback(self):
        msg = String()
        msg.data = f'Hello World {self.i}'
        self.publisher_.publish(msg)
        self.get_logger().info(f"Publishing: {msg.data}")
        self.i += 1

def main(args=None):
    print(f"hello world!")

    rclpy.init(args=args)
    offboard_control = OffboardControl()
    rclpy.spin(offboard_control)

    offboard_control.destroy_node()
    rclpy.shutdown()
    logger = None



if __name__ == '__main__':
    print(f"sup hoes!!")
    try:
        main()
    except Exception as e:
        print(f"Error running main: {e}")
        traceback.print_exc()



