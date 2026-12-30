# 1. 自动解绑占用 D435i IMU 的内核 hid-generic 驱动
for dev in /sys/bus/hid/drivers/hid-generic/0003:8086:0B3A.*; do
    echo $(basename "$dev") | sudo tee /sys/bus/hid/drivers/hid-generic/unbind
done

# 2. 赋予 USB 总线普通用户读写权限
sudo chmod -R 777 /dev/bus/usb/

