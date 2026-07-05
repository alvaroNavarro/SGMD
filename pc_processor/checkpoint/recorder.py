import os
import shutil
import logging
import sys
import tensorboardX


class _NullSummaryWriter(object):
    def add_scalar(self, *args, **kwargs):
        return None

    def add_image(self, *args, **kwargs):
        return None

    def close(self):
        return None


class Recorder(object):
    def __init__(self, settings, save_path, use_tensorboard=True, inference=False):
        print('>> Init a recoder at ', save_path)
        self.save_path = save_path
        self.settings = settings
        self.code_path = os.path.join(self.save_path, "code")
        self.log_path = os.path.join(self.save_path, "log")
        #self.descriptor_path = os.path.join(self.save_path, "descriptors")
        #self.img_features_path = os.path.join(self.save_path, "image_features")
        #self.images_path = os.path.join(self.save_path, "images")
        self.batch_logs_path = None
        self.code_file_extension = [".py", ".yml", ".yaml", ".sh"]
        self.ignore_file_extension = [".pyc"]
        self.checkpoint_path = None
        if use_tensorboard:
            self.tensorboard = tensorboardX.SummaryWriter(logdir=self.save_path)
        else:
            self.tensorboard = _NullSummaryWriter()

        if inference:
             if not os.path.isdir(self.log_path):
                os.makedirs(self.log_path)

        else:
            if not os.path.isdir(self.log_path):
                os.makedirs(self.log_path)

        # init logger
        self.logger = self._initLogger()
        # save code and settings
        #self._saveConfig()

    def activate_phase(self, phase_path):
        os.makedirs(phase_path, exist_ok=True)
        self.checkpoint_path = os.path.join(phase_path, "checkpoint")
        self.batch_logs_path = os.path.join(phase_path, "features")

        if getattr(self.settings, "save_checkpoints", True):
            os.makedirs(self.checkpoint_path, exist_ok=True)
        if getattr(self.settings, "save_batch_features", False):
            os.makedirs(self.batch_logs_path, exist_ok=True)
        if (
            getattr(self.settings, "save_training_images", False)
            and getattr(self.settings, "active_phase", None)
            in getattr(self.settings, "training_image_phases", set())
        ):
            os.makedirs(self.settings.images_path, exist_ok=True)

    def _initLogger(self):
        logger = logging.getLogger("console")
        logger.propagate = False
        file_formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
        console_formatter = logging.Formatter('%(message)s')
        # file log
        file_handler = logging.FileHandler(os.path.join(self.log_path, "console.log"))
        file_handler.setFormatter(file_formatter)

        # console log
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(console_formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        logger.setLevel(logging.INFO)
        return logger

    def _checkFileExtension(self, file_name):
        for k in self.code_file_extension:
            if k in file_name:
                for kk in self.ignore_file_extension:
                    if kk in file_name:
                        return False
                return True
        return False

    def _copyFiles(self, root_path, target_path):
        file_list = os.listdir(root_path)
        for file_name in file_list:
            file_path = os.path.join(root_path, file_name)
            if os.path.isdir(file_path) and "log_" not in file_path:
                dst_path = os.path.join(target_path, file_path)
                self._copyFiles(file_path, dst_path)
            else:
                if self._checkFileExtension(file_name):
                    if not os.path.isdir(target_path):
                        os.makedirs(target_path)
                    dst_file = os.path.join(target_path, file_name)
                    shutil.copyfile(file_path, dst_file)
                
    def _saveConfig(self):
        # copy code files
        self._copyFiles(root_path="./", target_path=self.code_path)

        # write settings to file
        with open(os.path.join(self.log_path, "settings.log"), "w") as f:
            for k, v in self.settings.__dict__.items():
                f.write("{}: {}\n".format(k, v))
