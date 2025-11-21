from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'rain_autonomous_forklift_trk_risk'

setup(
    name=package_name,
    version='0.0.1',
    # 'test' 디렉토리를 제외한 모든 패키지 자동 탐색
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch 파일 설치
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        # Config 파일 설치
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        # RViz 설정 파일 설치
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools', 'numpy', 'scipy', 'pyyaml', 'easydict', 'matplotlib', 'opencv-python'],
    zip_safe=True,
    maintainer='rain',
    maintainer_email='rain@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # '노드실행이름 = 패키지.모듈:함수'
            'rain_autonomous_forklift_trk_risk = rain_autonomous_forklift_trk_risk.object_tracker_spatial_risk:main'
        ],
    },
)