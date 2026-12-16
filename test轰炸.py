import requests
import time

# 循环 10 次访问你的网页
for i in range(10):
    # 这里的地址换成你截图里那个 192.168... 的地址
    r = requests.get("http://127.0.0.1:5000/predict")
    print(f"第 {i+1} 次访问成功，状态码：{r.status_code}")
    time.sleep(0.5)