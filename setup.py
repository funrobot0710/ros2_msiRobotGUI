from setuptools import find_packages, setup

package_name = 'msi_robot_gui'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    # UI_window.py loads icons/maps relative to its own file -> install them next to it
    package_data={
        package_name + '.submodule': ['feather/icons/*', 'feather/maps/*'],
    },
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nvidia',
    maintainer_email='nvidia@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'robot_ui = msi_robot_gui.robot_ui:main'
        ],
    },
)
