from setuptools import find_packages, setup

package_name = 'trial1_py'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test', 'notebooks']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='factslab-egmc',
    maintainer_email='factslab-egmc@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'run1 = scripts.run1:main',
            'geom_run = scripts.geom_run:main',
            'id = scripts.id:main',
        ],
    },
)
