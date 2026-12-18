import math
import os
import csv

import pandas as pd
import numpy as np
from pose_detector import PoseDetector
from matplotlib import pyplot as plt
from face_blurring import FaceBlurring
from heatmap_generator import HeatmapGenerator
import cv2
import matplotlib.pyplot as plt


class RuleProvider:
    @staticmethod
    def _empty_result():
        return {
            'image_number': [],
            'back': [],
            'back_angle': [],
            'chair': [],
            'chair_angle': [],
            'monitor': [],
            'monitor_angle': [],
            'neck': [],
            'neck_angle': [],
            'arm': [],
            'arm_angle_r': [],
            'arm_angle_l': [],
            'trunck': [],
            'trunck_angle_r': [],
            'trunck_angle_l': []
        }

    def __init__(self, pose_detector):
        self.image = None
        self.points = None
        self.pose_detector = pose_detector
        self.circle_radius = 3
        self.line_thickness = 2
        self.description = ""
        # self.repetitive_pairs = []
        self.camera_view_point = "front"
        self.th = 0
        self.resize_factor = 1
        self.heatmap_generator = HeatmapGenerator()
        self.result = self._empty_result()

    def reset_result(self):
        """Reset accumulated per-image predictions and angle measurements."""
        self.result = self._empty_result()

    def get_labels(self, file_name):
        labels = dict()
        with open(file_name, 'r') as file:
            reader = csv.reader(file)
            for i, row in enumerate(reader):
                if i > 0:
                    labels[row[0]] = list(map(lambda x: int(x), row[1:]))
        return labels

    def get_posture_status(self, image, points, file_name, view_point, output_path, front_label_path, side_label_path,
                           draw_joint_points=True, save_plots=True):
        os.makedirs(output_path, exist_ok=True)
        name_parts = file_name.split(sep='.')[0].split(sep='_')
        self.result['image_number'].append(name_parts[1] if len(name_parts) > 1 else name_parts[0])
        self.description = ""
        self.image = image
        self.original_image = image.copy()  # untouched frame, no joints/vectors drawn on it
        self.points = points
        self.camera_view_point = view_point
        self.output_path = output_path
        figsize = (int(image.shape[0] * self.resize_factor), int(image.shape[1] * self.resize_factor))
        if view_point == "front":
            self.figure_front, self.axs_front = plt.subplots(1, 3)  # , figsize=figsize)
            self.figure_front.tight_layout()
            arm_score = 1
            phone_score = 1
            trunk_score = 1
            self.labels = self.get_labels(front_label_path) if front_label_path and os.path.exists(front_label_path) else {}
        else:
            self.figure_side, self.axs_side = plt.subplots(1, 3)  # , figsize=figsize)
            self.figure_side.tight_layout()
            chair_score = 1
            backrest_score = 1
            monitor_score = 1
            self.labels = self.get_labels(side_label_path) if side_label_path and os.path.exists(side_label_path) else {}
        # mouse_score = 1
        posture_status = False
        self.file_name = os.path.splitext(file_name)[0]
        if draw_joint_points and save_plots:
            self.display_joint_points(file_name)

        print(f'ROSA score is checking for {file_name} ...\n')

        if self.camera_view_point == "side":
            # Chair Height & Pan Depth (3/7)
            chair_score = self.get_chair_score()
            self.result['chair'].append(chair_score)

            # Backrest (2/5)
            backrest_score = self.get_backrest_score()
            self.result['back'].append(backrest_score)

            # Monitor (0/6)
            monitor_score = self.get_monitor_score()
            self.result['monitor'].append(monitor_score)
            if save_plots:
                self.figure_side.savefig(f'{self.output_path}/{self.file_name}.JPG')
            plt.close(self.figure_side)
        else:
            # Armrest (3/4)
            arm_score = self.get_arm_score()
            self.result['arm'].append(arm_score)
            trunk_score = self.get_trunk_score()
            self.result['trunck'].append(trunk_score)

            # Telephone (1/3)
            phone_score = self.get_phone_score()
            self.result['neck'].append(phone_score)
            if save_plots:
                self.figure_front.savefig(f'{self.output_path}/{self.file_name}.JPG')
            plt.close(self.figure_front)

        if self.camera_view_point == 'side':
            print(f'chair score is: {chair_score}\n'
                  f'backrest score is: {backrest_score}\n'
                  f'monitor score is: {monitor_score}\n')
        else:
            print(f'arm score is: {arm_score}\n'
                  f'phone score is: {phone_score}\n')

        if save_plots:
            if self.camera_view_point == 'side':
                heatmap_scores = {'chair': chair_score, 'back': backrest_score, 'monitor': monitor_score}
            else:
                heatmap_scores = {'arm': arm_score, 'neck': phone_score, 'trunk': trunk_score}
            self.heatmap_generator.generate(self.original_image, self.points, self.pose_detector, heatmap_scores,
                                            output_path=f'{self.output_path}/heatmaps', file_name=self.file_name)

        return posture_status

    def get_chair_score(self):
        self.get_blure_image()
        axis = self.axs_side[0]
        self.axs_side[0].set_title('Chair Score')
        self.axs_side[0].axis('off')
        # axis.imshow(self.blured_image)
        axis.imshow(self.resize(self.blured_image))

        chair_score = 1
        diff_x_rknee_rhip = None
        diff_x_lknee_lhip = None

        r_hip_knee_ankle_angle = self.get_r_hip_knee_ankle_angle()
        l_hip_knee_ankle_angle = self.get_l_hip_knee_ankle_angle()

        # if r_hip_knee_ankle_angle or l_hip_knee_ankle_angle:
        #     if r_hip_knee_ankle_angle:
        #         r_hip_knee_ankle_points = [self.pose_detector.RHip, self.pose_detector.RKnee, self.pose_detector.RAnkle]
        #         diff_x_rknee_rhip = self.points[self.pose_detector.RKnee][0] - self.points[self.pose_detector.RHip][0]
        #         #import pudb; pu.db
        #         if r_hip_knee_ankle_angle < (86 - self.th):
        #             r_chair_score = 2
        #             c = 'red'
        #             self.description = self.description + f'Right hip_knee_ankle angle: {r_hip_knee_ankle_angle}\n'
        #         elif r_hip_knee_ankle_angle > (104 + self.th):
        #             r_chair_score = 2
        #             c = 'red'
        #             self.description = self.description + f'Right hip_knee_ankle angle: {r_hip_knee_ankle_angle}\n'
        #         else:
        #             c = 'green'
        #             r_chair_score = 1
        #             self.description = self.description + \
        #                                f'Right knee status is in CORRECT POSTURE - right hip_knee_ankle angle: {r_hip_knee_ankle_angle}\n'
        #         self.draw_lines_between_pairs(axis, r_hip_knee_ankle_points, c)
        #         self.put_text_add_description(axis, self.output_path, self.file_name, 'Right leg angle', r_hip_knee_ankle_angle, c)
        l_chair_score = None
        if l_hip_knee_ankle_angle is not None:
            l_hip_knee_ankle_points = [self.pose_detector.LHip, self.pose_detector.LKnee, self.pose_detector.LAnkle]
            diff_x_lknee_lhip = self.points[self.pose_detector.LKnee][0] - self.points[self.pose_detector.LHip][0]
            if l_hip_knee_ankle_angle < (86 - 6):
                l_chair_score = 2
                c = 'red'
                self.description = self.description + f'Left hip_knee_ankle angle: {l_hip_knee_ankle_angle}\n'
            elif l_hip_knee_ankle_angle > (104 + 0):
                l_chair_score = 2
                c = 'red'
                self.description = self.description + f'Left hip_knee_ankle angle: {l_hip_knee_ankle_angle}\n'
            else:
                c = 'green'
                l_chair_score = 1
                self.description = self.description + \
                                   f'Left knee status is in CORRECT POSTURE - left hip_knee_ankle angle: {l_hip_knee_ankle_angle}\n'
            self.draw_lines_between_pairs(axis, l_hip_knee_ankle_points, c)
            self.put_text_add_description(axis, self.output_path, self.file_name, 'Left leg angle',
                                          l_hip_knee_ankle_angle, c, 10, 60)
        else:
            print("Not Enough Info")
            self.put_text_add_description(axis, self.output_path, self.file_name, "Not Enough Info", None, 'red')
            l_chair_score = None
        # import pudb; pu.db
        # axis.imshow(self.resize(self.blured_image))
        self.result['chair_angle'].append(l_hip_knee_ankle_angle)
        return l_chair_score

    def get_arm_score(self):
        arm_score = 1
        self.get_blure_image()
        axis = self.axs_front[0]
        self.axs_front[0].set_title('Armrest Score')
        self.axs_front[0].axis('off')
        axis.imshow(self.resize(self.blured_image))
        final_angle = None
        # if True: #self.camera_view_point == "front": ###################################################
        neck_point = self._get_neck_point()
        if neck_point is not None:
            shoulders_neck_angle = self.get_angle_between_points(
                self.points[self.pose_detector.RShoulder],
                neck_point,
                self.points[self.pose_detector.LShoulder]
            )
            if shoulders_neck_angle is not None:
                if shoulders_neck_angle < 160:
                    arm_score = 2
                    c = 'red'
                    self.description = self.description + f'Shoulders are SHRUGGED - shoulders_neck angle: {shoulders_neck_angle} \n'
                else:
                    c = 'green'
                    self.description = self.description + f'Shoulders are in NORMAL POSTURE - shoulders_neck angle: {shoulders_neck_angle} \n'
                shoulders_neck_points = [
                    self.points[self.pose_detector.RShoulder],
                    neck_point,
                    self.points[self.pose_detector.LShoulder]
                ]
                self.draw_lines_between_pairs(axis, shoulders_neck_points, c, is_point_pixel=True)
                self.put_text_add_description(axis, self.output_path, self.file_name, 'Neck angle',
                                              shoulders_neck_angle, c)
            else:
                print("Not Enough Info")
                self.put_text_add_description(axis, self.output_path, self.file_name, "NEI ", None, 'red')
        else:
            print("Not Enough Info")
            self.put_text_add_description(axis, self.output_path, self.file_name, "NEI shrogged ", None, 'red')
        #########################################################################################
        r_elbow_shoulder_hip_angle = self.get_r_elbow_shoulder_hip_angle()
        l_elbow_shoulder_hip_angle = self.get_l_elbow_shoulder_hip_angle()

        r_elbow_shoulder_hip_angle_points = [self.pose_detector.RElbow, self.pose_detector.RShoulder,
                                             self.pose_detector.RHip]

        l_elbow_shoulder_hip_angle_points = [self.pose_detector.LElbow, self.pose_detector.LShoulder,
                                             self.pose_detector.LHip]
        if r_elbow_shoulder_hip_angle is not None or l_elbow_shoulder_hip_angle is not None:
            if r_elbow_shoulder_hip_angle is not None:
                if r_elbow_shoulder_hip_angle > 40:
                    arm_score += 1
                    c = 'red'
                    self.description = self.description + f'Right elbow is NOT INLINE with right shoulder - ' \
                                                          f'Angle between right shoulder_elbow and vertical axis: ' \
                                                          f'{r_elbow_shoulder_hip_angle}\n'
                else:
                    c = 'green'
                    self.description = self.description + f'Right elbow is INLINE with right shoulder - ' \
                                                          f'Angle between right shoulder_elbow and vertical axis: ' \
                                                          f'{r_elbow_shoulder_hip_angle}\n'
                self.draw_lines_between_pairs(axis, r_elbow_shoulder_hip_angle_points, c)
                self.put_text_add_description(axis, self.output_path, self.file_name, 'Right elbow angle',
                                              r_elbow_shoulder_hip_angle, c, 10, 60)

            if l_elbow_shoulder_hip_angle is not None:
                if l_elbow_shoulder_hip_angle > 40:
                    arm_score += 1
                    c = 'red'
                    self.description = self.description + f'Left elbow is NOT INLINE with left shoulder - ' \
                                                          f'Angle between left shoulder_elbow and vertical axis:' \
                                                          f' {l_elbow_shoulder_hip_angle}\n'
                else:
                    c = 'green'
                    self.description = self.description + f'Left elbow is INLINE with left shoulder - ' \
                                                          f'Angle between left shoulder_elbow and vertical axis: ' \
                                                          f'{l_elbow_shoulder_hip_angle}\n'
                self.draw_lines_between_pairs(axis, l_elbow_shoulder_hip_angle_points, c)
                self.put_text_add_description(axis, self.output_path, self.file_name, 'Left elbow angle',
                                              l_elbow_shoulder_hip_angle, c, 10, 90)
            if self.file_name in self.labels:
                arm_label = self.labels[self.file_name][0] + self.labels[self.file_name][1] - 1
            else:
                arm_label = 1
            self.put_score_label(axis, 'arm', arm_score, arm_label)
        else:
            print("Not Enough Info")
            self.put_text_add_description(axis, self.output_path, self.file_name, "Not Enough Info", None, 'red', 10,
                                          120)
            arm_score = None
        # import pudb; pu.db
        # plt.show()
        self.result['arm_angle_r'].append(r_elbow_shoulder_hip_angle)
        self.result['arm_angle_l'].append(l_elbow_shoulder_hip_angle)
        if arm_score is not None and arm_score > 3:
            arm_score = 3
        return arm_score

    def get_backrest_score(self):
        self.get_blure_image()
        axis = self.axs_side[1]
        self.axs_side[1].set_title('Backrest Score')
        self.axs_side[1].axis('off')
        # axis.imshow(self.blured_image)
        axis.imshow(self.resize(self.blured_image))
        backrest_score = 1
        mid_shoulder_hip_knee = None
        if (((self.points[self.pose_detector.LHip] is not None) and
             (self.points[self.pose_detector.LShoulder] is not None)) or
                ((self.points[self.pose_detector.RHip] is not None) and
                 (self.points[self.pose_detector.RShoulder] is not None))):

            if self.points[self.pose_detector.RHip] is None:  # if one of the hips is not available
                self.points[self.pose_detector.RHip] = self.points[self.pose_detector.LHip]
            elif self.points[self.pose_detector.LHip] is None:
                self.points[self.pose_detector.LHip] = self.points[self.pose_detector.RHip]

            if self.points[self.pose_detector.RShoulder] is None:  # if one of the shoulders is not available
                self.points[self.pose_detector.RShoulder] = self.points[self.pose_detector.LShoulder]
            elif self.points[self.pose_detector.LShoulder] is None:
                self.points[self.pose_detector.LShoulder] = self.points[self.pose_detector.RShoulder]

            # middle of shoulders (x coordinate)
            MidHip = tuple(((np.array(self.points[self.pose_detector.RHip]) +
                             np.array(self.points[self.pose_detector.LHip])) / 2).astype(int))
            MidShoulder = tuple(((np.array(self.points[self.pose_detector.RShoulder]) +
                                  np.array(self.points[self.pose_detector.LShoulder])) / 2).astype(int))

            # import pudb; pu.db
            mid_shoulder_hip_knee = self.get_mid_shoulder_hip_knee_angle(MidHip, MidShoulder)
            mid_shoulder_hip_knee_points = [[list(MidShoulder)[0], list(MidShoulder)[1]],
                                            [list(MidHip)[0], list(MidHip)[1]],
                                            [list(MidHip)[0] - 50, list(MidHip)[1]]]
            if mid_shoulder_hip_knee is not None:
                if mid_shoulder_hip_knee < (79):
                    backrest_score = 2
                    c = 'red'
                    self.description = self.description + f'Back rest is BENT FORWARD from - ' \
                                                          f'mid shoulder_hip_knee angle: {mid_shoulder_hip_knee}\n'
                elif mid_shoulder_hip_knee > (108):
                    backrest_score = 2
                    self.description = self.description + f'Back rest is BENT BACKWARD - ' \
                                                          f'mid shoulder_hip_knee angle: {mid_shoulder_hip_knee}\n'
                    c = 'red'
                else:
                    c = 'green'
                    self.description = self.description + f'Back rest is NORMAL - ' \
                                                          f'mid shoulder_hip_knee angle: {mid_shoulder_hip_knee}\n'

                self.draw_lines_between_pairs(axis, mid_shoulder_hip_knee_points, c, True)
                self.put_text_add_description(axis, self.output_path, self.file_name, 'back angle', mid_shoulder_hip_knee,
                                              c, 10, 30)
                back_label = self.labels[self.file_name][1] if self.file_name in self.labels else 1
                self.put_score_label(axis, 'back rest', backrest_score, back_label)
            else:
                print("Not Enough Info")
                self.put_text_add_description(axis, self.output_path, self.file_name, "Not Enough Info", None, 'red')
                backrest_score = None

        else:
            print("Not Enough Info")
            self.put_text_add_description(axis, self.output_path, self.file_name, "Not Enough Info", None, 'red')
            backrest_score = None
        # import pudb; pu.db
        # axis.imshow(self.blured_image)
        self.result['back_angle'].append(mid_shoulder_hip_knee)
        return backrest_score

    def get_monitor_score(self):
        monitor_score = 1
        self.get_blure_image()
        axis = self.axs_side[2]
        self.axs_side[2].set_title('monitor_score')
        self.axs_side[2].axis('off')
        axis.imshow(self.resize(self.blured_image))

        l_ear_shoulder_vertical_angle, virtual_point = self.get_l_ear_shoulder_vertical()
        l_ear_eye_pitch_angle = self.get_l_ear_eye_pitch_angle()

        if l_ear_shoulder_vertical_angle is not None:
            if l_ear_shoulder_vertical_angle > 25:
                monitor_score = 2
                c = 'red'
                self.description = self.description + f'Neck is BENT FORWARD from left side view - ' \
                                                      f'left ear_shoulder_vertical angle: {l_ear_shoulder_vertical_angle} \n'
            elif l_ear_eye_pitch_angle is not None and l_ear_eye_pitch_angle > 20:
                monitor_score = 3
                c = 'red'
                self.description = self.description + f'Neck is EXTENDED UPWARD from left side view - ' \
                                                      f'left ear_eye pitch angle: {l_ear_eye_pitch_angle} \n'
            else:
                c = 'green'
                self.description = self.description + f'Neck is NORMAL from left side view - ' \
                                                      f'left ear_shoulder_vertical angle: {l_ear_shoulder_vertical_angle} \n'
            self.draw_lines_between_pairs(axis, [self.pose_detector.LEar, self.pose_detector.LShoulder], c)
            if virtual_point is not None:
                self.draw_lines_between_pairs(
                    axis,
                    [self.points[self.pose_detector.LShoulder], virtual_point],
                    'red',
                    is_point_pixel=True,
                    linestyle=':'
                )
            self.put_text_add_description(axis, self.output_path, self.file_name, 'neck angle',
                                          l_ear_shoulder_vertical_angle, c)
            monitor_label = self.labels[self.file_name][2] if self.file_name in self.labels else 1
            self.put_score_label(axis, 'monitor', monitor_score, monitor_label)
        else:
            print("Not Enough Info")
            self.put_text_add_description(axis, self.output_path, self.file_name, "Not Enough Info", None, 'red')
            monitor_score = None

        self.result['monitor_angle'].append(l_ear_shoulder_vertical_angle)
        return monitor_score

    def get_phone_score(self):
        phone_score = 1
        self.get_blure_image()
        axis = self.axs_front[1]
        self.axs_front[1].set_title('phone_score')
        self.axs_front[1].axis('off')
        axis.imshow(self.resize(self.blured_image))
        two_eyes_two_shoulders_angle = self.get_angle_between_shoulders_and_eyes()
        two_eyes_points = [self.pose_detector.REye, self.pose_detector.LEye]
        two_shoulders_points = [self.pose_detector.RShoulder, self.pose_detector.LShoulder]

        if two_eyes_two_shoulders_angle is not None:
            if math.fabs(two_eyes_two_shoulders_angle) > 16:
                phone_score += 1
                c = 'red'
                self.description = self.description + f'Neck is TWISTED / BENT SIDEWAYS - ' \
                                                      f'angle between eyes and shoulders: {two_eyes_two_shoulders_angle}\n'
            else:
                c = 'green'
                self.description = self.description + f'Neck is NOT TWISTED / BENT SIDEWAYS - ' \
                                                      f'angle between eyes and shoulders: {two_eyes_two_shoulders_angle}\n'

            self.draw_lines_between_pairs(axis, two_eyes_points, c)
            self.draw_lines_between_pairs(axis, two_shoulders_points, c)
            self.put_text_add_description(axis, self.output_path, self.file_name, 'neck angle',
                                          two_eyes_two_shoulders_angle, c, 10, 30)
            neck_label = self.labels[self.file_name][2] if self.file_name in self.labels else 1
            self.put_score_label(axis, 'phone', phone_score, neck_label)
        else:
            print("Not Enough Info")
            self.put_text_add_description(axis, self.output_path, self.file_name, "Not Enough Info", None, 'red')
            phone_score = None

        self.result['neck_angle'].append(two_eyes_two_shoulders_angle)
        return phone_score

    #############################################################################################

    def get_trunk_score(self):
        self.get_blure_image()
        axis = self.axs_front[2]
        self.axs_front[2].set_title('Trunk Score')
        self.axs_front[2].axis('off')
        # axis.imshow(self.blured_image)
        axis.imshow(self.resize(self.blured_image))
        backrest_score = 1
        # import pudb; pu.db
        if self.points[self.pose_detector.RHip] and self.points[self.pose_detector.RShoulder]:
            r_shoulder_hip_vertical_angle = self.get_r_shoulder_hip_vertical_angle()
            r_shoulder_hip_vertical_points = [self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.RHip],
                                              (self.points[self.pose_detector.RHip][0],
                                               self.points[self.pose_detector.RHip][1] - 100)]
        else:
            r_shoulder_hip_vertical_angle = None

        if self.points[self.pose_detector.LHip] and self.points[self.pose_detector.LShoulder]:
            l_shoulder_hip_vertical_angle = self.get_l_shoulder_hip_vertical_angle()
            l_shoulder_hip_vertical_points = [self.points[self.pose_detector.LShoulder],
                                              self.points[self.pose_detector.LHip],
                                              (self.points[self.pose_detector.LHip][0],
                                               self.points[self.pose_detector.LHip][1] - 100)]
        else:
            l_shoulder_hip_vertical_angle = None

        if r_shoulder_hip_vertical_angle is not None or l_shoulder_hip_vertical_angle is not None:
            if r_shoulder_hip_vertical_angle is not None and l_shoulder_hip_vertical_angle is not None:
                max_trunk_angle = max(r_shoulder_hip_vertical_angle, l_shoulder_hip_vertical_angle)
                if max_trunk_angle > 15:
                    backrest_score = 2
                    c = 'red'
                    self.description = self.description + f'Trunk is TILTED LATERALLY - ' \
                                                          f'max shoulder_hip_vertical angle: {max_trunk_angle}\n'
                else:
                    c = 'green'
                    self.description = self.description + f'Trunk is NORMAL - ' \
                                                          f'max shoulder_hip_vertical angle: {max_trunk_angle}\n'
                self.draw_lines_between_pairs(axis, r_shoulder_hip_vertical_points[:2], c, True)
                self.draw_lines_between_pairs(axis, r_shoulder_hip_vertical_points[1:], 'red', True, linestyle=':')
                self.draw_lines_between_pairs(axis, l_shoulder_hip_vertical_points[:2], c, True)
                self.draw_lines_between_pairs(axis, l_shoulder_hip_vertical_points[1:], 'red', True, linestyle=':')
                self.put_text_add_description(axis, self.output_path, self.file_name, 'back angle_r',
                                              r_shoulder_hip_vertical_angle, c, 9, 30)
                self.put_text_add_description(axis, self.output_path, self.file_name, 'back angle_l',
                                              l_shoulder_hip_vertical_angle, c, 9, 60)

            elif r_shoulder_hip_vertical_angle is not None:
                if r_shoulder_hip_vertical_angle > 15:
                    backrest_score = 2
                    c = 'red'
                    self.description = self.description + f'Trunk is TILTED LATERALLY - ' \
                                                          f'right shoulder_hip_vertical angle: {r_shoulder_hip_vertical_angle}\n'
                else:
                    c = 'green'
                    self.description = self.description + f'Trunk is NORMAL - ' \
                                                          f'right shoulder_hip_vertical angle: {r_shoulder_hip_vertical_angle}\n'
                self.draw_lines_between_pairs(axis, r_shoulder_hip_vertical_points[:2], c, True)
                self.draw_lines_between_pairs(axis, r_shoulder_hip_vertical_points[1:], 'red', True, linestyle=':')
                self.put_text_add_description(axis, self.output_path, self.file_name, 'back angle_r',
                                              r_shoulder_hip_vertical_angle, c, 9, 30)
            elif l_shoulder_hip_vertical_angle is not None:
                if l_shoulder_hip_vertical_angle > 15:
                    backrest_score = 2
                    c = 'red'
                    self.description = self.description + f'Trunk is TILTED LATERALLY - ' \
                                                          f'left shoulder_hip_vertical angle: {l_shoulder_hip_vertical_angle}\n'
                else:
                    c = 'green'
                    self.description = self.description + f'Trunk is NORMAL - ' \
                                                          f'left shoulder_hip_vertical angle: {l_shoulder_hip_vertical_angle}\n'
                self.draw_lines_between_pairs(axis, l_shoulder_hip_vertical_points[:2], c, True)
                self.draw_lines_between_pairs(axis, l_shoulder_hip_vertical_points[1:], 'red', True, linestyle=':')
                self.put_text_add_description(axis, self.output_path, self.file_name, 'back angle_l',
                                              l_shoulder_hip_vertical_angle, c, 9, 30)

            trunk_back_label = self.labels[self.file_name][3] if self.file_name in self.labels else 1
            self.put_score_label(axis, 'back rest', backrest_score, trunk_back_label)

        else:
            print("Not Enough Info")
            self.put_text_add_description(axis, self.output_path, self.file_name, "Not Enough Info", None, 'red')
            backrest_score = None
            # import pudb; pu.db
            # axis.imshow(self.blured_image)
        self.result['trunck_angle_r'].append(r_shoulder_hip_vertical_angle)
        self.result['trunck_angle_l'].append(l_shoulder_hip_vertical_angle)
        return backrest_score

    def get_angle_between_shoulders_and_eyes(self):
        if self.points[self.pose_detector.LEye] and self.points[self.pose_detector.REye] and \
                self.points[self.pose_detector.LShoulder] and self.points[self.pose_detector.RShoulder]:
            v1 = np.array(self.points[self.pose_detector.LEye]) - np.array(self.points[self.pose_detector.REye])
            v2 = np.array(self.points[self.pose_detector.LShoulder]) - np.array(
                self.points[self.pose_detector.RShoulder])
            angle = self.get_angle_between_lines(v1, v2)
            if angle is None:
                return None
            else:
                return round(angle, 1)
        else:
            return None

    def get_r_hip_knee_ankle_angle(self):
        # rHipKneeAnkle_pairs = [[8, 9], [9, 10]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.RHip],
                                              self.points[self.pose_detector.RKnee],
                                              self.points[self.pose_detector.RAnkle])
        return angle

    def get_l_hip_knee_ankle_angle(self):
        # lHipKneeAnkle_pairs = [[11, 12], [12, 13]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.LHip],
                                              self.points[self.pose_detector.LKnee],
                                              self.points[self.pose_detector.LAnkle])
        return angle

    def get_r_elbow_shoulder_hip_angle(self):
        angle = self.get_angle_between_points(self.points[self.pose_detector.RElbow],
                                              self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.RHip])
        return angle

    def get_l_elbow_shoulder_hip_angle(self):
        angle = self.get_angle_between_points(self.points[self.pose_detector.LElbow],
                                              self.points[self.pose_detector.LShoulder],
                                              self.points[self.pose_detector.LHip])
        return angle

    def get_shoulders_neck_angle(self):
        # shoulders_neck_pairs = [[2, 1], [1, 5]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.Neck],
                                              self.points[self.pose_detector.LShoulder])
        return angle

    def get_r_neck_shoulder_elbow_angle(self):
        # rNeckShoulderElbow_pairs = [[1, 2], [2, 3]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.Neck],
                                              self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.RElbow])
        return angle

    def get_l_neck_shoulder_elbow_angle(self):
        # lNeckShoulderElbow_pairs = [[1, 5], [5, 6]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.Neck],
                                              self.points[self.pose_detector.LShoulder],
                                              self.points[self.pose_detector.LElbow])
        return angle

    def get_r_shoulder_hip_vertical_angle(self):
        angle = self.get_angle_between_vector_and_vertical_axis(
            np.array(self.points[self.pose_detector.RHip]) - np.array(self.points[self.pose_detector.RShoulder]))
        return angle

    def get_l_shoulder_hip_vertical_angle(self):
        angle = self.get_angle_between_vector_and_vertical_axis(
            np.array(self.points[self.pose_detector.LHip]) - np.array(self.points[self.pose_detector.LShoulder]))
        return angle

    def get_mid_shoulder_hip_knee_angle(self, MidHip, MidShoulder):
        angle = self.get_angle_between_vector_and_horizontal_axis(
            np.array(MidHip) - np.array(MidShoulder))
        return angle

    def get_mid_shoulder_hip_vertical_angle(self, MidHip, MidShoulder):
        angle = self.get_angle_between_vector_and_vertical_axis(
            np.array(MidHip) - np.array(MidShoulder))
        return angle

    def get_r_shoulder_elbow_wrist(self):
        # r_shoulder_elbow_wrist_pairs = [[2, 3], [3, 4]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.RElbow],
                                              self.points[self.pose_detector.RWrist])
        return angle

    def get_l_shoulder_elbow_wrist(self):
        # l_shoulder_elbow_wrist_pairs = [[5, 6], [6, 7]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.LShoulder],
                                              self.points[self.pose_detector.LElbow],
                                              self.points[self.pose_detector.LWrist])
        return angle

    def get_r_hip_shoulder_elbow_angle(self):
        # rHipShoulderElbow_pairs = [[3, 2], [2, 8]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.RElbow],
                                              self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.RHip])
        return angle

    def get_l_hip_shoulder_elbow_angle(self):
        # lHipShoulderElbow_pairs = [[6, 5], [5, 11]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.LElbow],
                                              self.points[self.pose_detector.LShoulder],
                                              self.points[self.pose_detector.LHip])
        return angle

    def get_r_shoulder_elbow_wrist_angle(self):
        # rShoulderElbowWrist_pairs = [[2, 3], [3, 4]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.RElbow],
                                              self.points[self.pose_detector.RWrist])
        return angle

    def get_l_shoulder_elbow_wrist_angle(self):
        # lShoulderElbowWrist_pairs = [[5, 6], [6, 7]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.LShoulder],
                                              self.points[self.pose_detector.LElbow],
                                              self.points[self.pose_detector.LWrist])
        return angle

    def get_r_hip_shoulder_ear_angle(self):
        # r_hip_shoulder_ear_pairs = [[8, 2], [2, 16]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.RHip],
                                              self.points[self.pose_detector.RShoulder],
                                              self.points[self.pose_detector.REar])
        return angle

    def get_l_hip_shoulder_ear_angle(self):
        # l_hip_shoulder_ear_pairs = [[11, 5], [5, 17]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.LHip],
                                              self.points[self.pose_detector.LShoulder],
                                              self.points[self.pose_detector.LEar])
        return angle

    def _get_neck_point(self):
        """Return detector Neck keypoint if available, else compute shoulder midpoint."""
        if hasattr(self.pose_detector, 'Neck'):
            return self.points[self.pose_detector.Neck]
        l_sho = self.points[self.pose_detector.LShoulder]
        r_sho = self.points[self.pose_detector.RShoulder]
        if l_sho is not None and r_sho is not None:
            return (int((l_sho[0] + r_sho[0]) / 2), int((l_sho[1] + r_sho[1]) / 2))
        return None

    def get_l_ear_eye_pitch_angle(self):
        """Upward head pitch in degrees (positive when left eye is higher than left ear)."""
        ear = self.points[self.pose_detector.LEar]
        eye = self.points[self.pose_detector.LEye]
        if ear is not None and eye is not None:
            return round(math.degrees(math.atan2(ear[1] - eye[1], abs(eye[0] - ear[0]) + 1e-6)), 1)
        return None

    def get_l_ear_shoulder_vertical(self):
        if self.points[self.pose_detector.LEar] and self.points[self.pose_detector.LShoulder]:
            virtual_point = (self.points[self.pose_detector.LShoulder][0], self.points[self.pose_detector.LEar][1])
            angle = self.get_angle_between_points(self.points[self.pose_detector.LEar],
                                                  self.points[self.pose_detector.LShoulder],
                                                  virtual_point)
            return angle, virtual_point
        return None, None

    def get_l_ear_shoulder_horizental(self):
        if self.points[self.pose_detector.LEar] and self.points[self.pose_detector.LShoulder]:
            virtual_point = (self.points[self.pose_detector.LEar][0], self.points[self.pose_detector.LShoulder][1])
            angle = self.get_angle_between_points(self.points[self.pose_detector.LEar],
                                                  self.points[self.pose_detector.LShoulder],
                                                  virtual_point)
            return angle
        return None

    def get_r_ear_eye_shoulder_angle(self):
        # l_ear_eye_shoulder_pairs = [[16, 14], [14, 2]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.REye],
                                              self.points[self.pose_detector.REar],
                                              self.points[self.pose_detector.RShoulder])
        return angle

    def get_l_ear_eye_shoulder_angle(self):
        # l_ear_eye_shoulder_pairs = [[17, 15], [15, 5]]
        angle = self.get_angle_between_points(self.points[self.pose_detector.LEye],
                                              self.points[self.pose_detector.LEar],
                                              self.points[self.pose_detector.LShoulder])
        return angle

    def get_angle_between_lines(self, v1, v2):
        len_v1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
        len_v2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)
        if len_v1 == 0 or len_v2 == 0:
            return None
        angle = math.acos(round(np.dot(v1, v2) / (len_v1 * len_v2), 5)) * 180 / math.pi
        if math.isnan(angle):
            return None
        return angle

    def calculate_distance_between_two_points(self, p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def get_angle_between_vector_and_horizontal_axis(self, v1):
        v2 = np.array([1, 0])
        len_v1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
        len_v2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)
        if len_v1 == 0:
            return None
        # return math.acos(round(np.dot(v1, v2) / (len_v1 * len_v2), 5)) * 180 / math.pi))
        return round(math.acos(round(np.dot(v1, v2) / (len_v1 * len_v2), 5)) * 180 / math.pi, 1)

    def get_angle_between_vector_and_vertical_axis(self, v1):
        if v1.any():
            v2 = np.array([0, 1])
            len_v1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
            len_v2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)
            if len_v1 == 0:
                return None
            return round(math.acos(round(np.dot(v1, v2) / (len_v1 * len_v2), 5)) * 180 / math.pi, 1)
        return None

    def get_vectors_between_points(self, p1, p2, p3, p4):
        v1 = np.array(p2) - np.array(p1)
        v2 = np.array(p4) - np.array(p3)
        return v1, v2

    def get_angle_between_points(self, p1, p2, p3):
        if p1 and p2 and p3:
            v1, v2 = self.get_vectors_between_points(p2, p1, p2, p3)
            angle = self.get_angle_between_lines(v1, v2)
            # import pudb; pu.db
            if angle is None:
                return None
            else:
                return round(angle, 1)
        else:
            return None

    def display_joint_points(self, file_name):
        joints_dir = os.path.join(self.output_path, 'joints')
        os.makedirs(joints_dir, exist_ok=True)
        for point in self.points:
            if point:
                cv2.circle(self.image, point, self.circle_radius, (0, 255, 0), thickness=-1, lineType=cv2.FILLED)
        cv2.imwrite(os.path.join(joints_dir, file_name), self.image)

    def draw_lines_between_pairs(self, axis, points, color, is_point_pixel=False, linestyle='-'):
        x = []
        y = []
        for point in points:
            if not is_point_pixel:
                x.append(self.points[point][0])
                y.append(self.points[point][1])
            else:
                x.append(point[0])
                y.append(point[1])

        # import pudb; pu.db
        axis.plot(list(np.array(x) * self.resize_factor), list(np.array(y) * self.resize_factor), c=color, linestyle=linestyle)

    def get_blure_image(self):
        # import pudb; pu.db
        img_copy = self.image.copy()
        img = np.array(img_copy)[:, :, ::-1]
        face_blur_provider = FaceBlurring()
        self.blured_image = face_blur_provider.blur_face(self.points, self.pose_detector.Nose, self.pose_detector.LEye,
                                                         self.pose_detector.REye, self.pose_detector.LEar,
                                                         self.pose_detector.REar, img)

    def put_text_add_description(self, axis, output_directory, file_name, rule_name, angle, color, x=10, y=30):
        angle_text = round(angle, 1) if angle is not None else None
        axis.text(int(x * self.resize_factor), int(y * self.resize_factor), f'{rule_name}: {angle_text}', color=color)

        with open(f'{output_directory}/log.txt', "a") as text_file:
            text_file.write(
                f'Description of {file_name}:\n{self.description}'
                f'*************************************************************************\n'
            )

    def put_score_label(self, axis, rule, score, label, x=1):
        pass

    def resize(self, image):
        return cv2.resize(image, None, fx=self.resize_factor, fy=self.resize_factor)