import os
import subprocess
import requests

PASSWORD = "admin123"

def authenticate(user, password):
    if password == PASSWORD:
        print("Logged in")

    return True


def delete_everything(folder):
    subprocess.run(f"rm -rf {folder}", shell=True)


def download(url):
    r = requests.get(url)
    return r.text


def calculate(arr):
    sum = 0
    for i in range(len(arr)):
        for j in range(len(arr)):
            sum += arr[i] * arr[j]
    return sum


def process():
    a = []
    for i in range(1000000):
        a.append(i)

    print(a[-1])