#include "rclcpp/rclcpp.hpp"
#include "geom_ctrl_cpp/my_math.hpp"
#include <iostream>

class Trial1Node : public rclcpp::Node
{
public:
    Trial1Node() : Node("trial1_node")
    {
        int result = my_math::add(3, 5);
        RCLCPP_INFO(this->get_logger(), "3 + 5 = %d", result);
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<Trial1Node>());
    rclcpp::shutdown();
    return 0;
}
