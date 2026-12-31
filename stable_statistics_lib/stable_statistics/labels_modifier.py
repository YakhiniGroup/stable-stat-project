import abc
from copy import deepcopy
from typing import List, Optional, Callable, Any, Union, Dict, Iterable

import numpy as np


class LabelsModifierBase(abc.ABC):
    def __init__(self):
        self._num_of_samples = 0

        self._avg_num_of_modified_labels = None
        self._original_labels: Optional[np.ndarray] = None
        self._modified_labels_list: Optional[List[np.ndarray]] = None
        self._expected_number_of_modified_labels_per_set: Optional[float] = None

    def modify_labels(self, original_labels: np.ndarray, number_of_sets_to_generate: int = 100) -> List[np.ndarray]:
        self._original_labels = np.array(original_labels)
        self._num_of_samples = len(self._original_labels)

        self._modified_labels_list: List[np.ndarray] = \
            self._create_modified_labels_list(number_of_sets_to_generate=number_of_sets_to_generate)

        self._avg_num_of_modified_labels = self._calculate_avg_number_of_modified_labels()
        self._expected_number_of_modified_labels_per_set = self._calculate_expected_number_of_modified_labels_per_set()

        return self._modified_labels_list

    def _calculate_avg_number_of_modified_labels(self) -> float:
        num_of_modified_labels = []
        for labels in self._modified_labels_list:
            num_of_modified_labels.append(
                (labels != self._original_labels).sum()
            )
        num_of_modified_labels = np.asarray(num_of_modified_labels)
        avg_num_of_modified_labels = num_of_modified_labels.mean()

        return avg_num_of_modified_labels

    def _calculate_expected_number_of_modified_labels_per_set(self) -> Optional[float]:
        # Should be implemented in each derived class if applicable
        return None

    @property
    def num_of_samples(self) -> int:
        return self._num_of_samples

    @property
    def last_modified_labels_list(self) -> List[np.ndarray]:
        return deepcopy(self._modified_labels_list)

    @property
    def last_original_labels(self) -> np.ndarray:
        return deepcopy(self._original_labels)

    @property
    def last_avg_num_of_modified_labels(self) -> float:
        return deepcopy(self._avg_num_of_modified_labels)

    @property
    def expected_number_of_modified_labels_per_set(self) -> float:
        return deepcopy(self._expected_number_of_modified_labels_per_set)

    @abc.abstractmethod
    def _create_modified_labels_list(self, number_of_sets_to_generate: int) -> List[np.ndarray]:
        pass


class IidLabelsModifier(LabelsModifierBase):
    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def _create_should_modify_matrix(self, number_of_sets_to_generate: int) -> np.ndarray:
        pass

    def _create_modified_labels_list(self, number_of_sets_to_generate: int) -> List[np.ndarray]:
        unique_labels = np.unique(self._original_labels, return_counts=False)
        if len(unique_labels) != 2:
            raise ValueError(f"Data must have exactly 2 labels ({len(unique_labels)} were found).")

        unique_labels_dict = {
            True: unique_labels[0],
            False: unique_labels[1]
        }

        labels_as_binary = (self._original_labels == unique_labels[0])
        labels_as_binary = labels_as_binary.reshape(self._num_of_samples, 1)
        labels_set_as_binary = np.tile(labels_as_binary, (1, number_of_sets_to_generate))

        should_modify = self._create_should_modify_matrix(number_of_sets_to_generate=number_of_sets_to_generate)

        # XOR:
        # label=True, should_modify=True --> modified_label=False
        # label=False, should_modify=True --> modified_label=True
        # label=True, should_modify=False --> modified_label=True
        # label=False, should_modify=False --> modified_label=False
        modified_labels_set_as_binary = np.logical_xor(labels_set_as_binary, should_modify)

        # Write the labels in the coding of the original ones (0/1, 1/2, True/False, text, ...)
        modified_labels_set = np.where(
            modified_labels_set_as_binary,
            unique_labels_dict[True],
            unique_labels_dict[False]
        )

        modified_labels_set_list = list(modified_labels_set.T)
        return modified_labels_set_list


class EquiprobableSwapModifier(IidLabelsModifier):

    def __init__(
        self,
        probability_to_swap_label: float = 0.1
    ):
        self._probability_to_swap_label = probability_to_swap_label

        super().__init__()

    @property
    def probability_to_swap_label(self) -> float:
        return self._probability_to_swap_label

    def _create_should_modify_matrix(self, number_of_sets_to_generate: int) -> np.ndarray:
        should_modify = np.random.rand(self._num_of_samples, number_of_sets_to_generate)
        should_modify = should_modify <= self._probability_to_swap_label

        return should_modify

    def _calculate_expected_number_of_modified_labels_per_set(self) -> Optional[float]:
        return self._num_of_samples * self._probability_to_swap_label


class NormalDistModifier(IidLabelsModifier):

    def __init__(
        self,
        normal_dist_mean: float = 0,
        normal_dist_std: float = 1,
        change_label_threshold: float = 0,
        change_if_above_threshold: bool = True
    ):
        self._normal_dist_mean = normal_dist_mean
        self._normal_dist_std = normal_dist_std
        self._change_label_threshold = change_label_threshold
        self._change_if_above_threshold = change_if_above_threshold

        super().__init__()

    def _create_should_modify_matrix(self, number_of_sets_to_generate: int) -> np.ndarray:
        should_modify = np.random.normal(
            loc=self._normal_dist_mean,
            scale=self._normal_dist_std,
            size=(self._num_of_samples, number_of_sets_to_generate)
        )

        if self._change_if_above_threshold:
            should_modify = should_modify >= self._change_label_threshold
        else:
            should_modify = should_modify <= self._change_label_threshold

        return should_modify


class FunctionPerSampleLabelsModifier(IidLabelsModifier):
    def __init__(
        self,
        function_per_sample,
        function_kwargs_per_sample=None,
    ):
        self._function_per_sample = function_per_sample
        self._function_kwargs_per_sample = function_kwargs_per_sample

        if self._function_kwargs_per_sample is None:
            self._function_kwargs_per_sample = dict()

        if not isinstance(self._function_kwargs_per_sample, (dict, list)):
            raise ValueError("function_kwargs_per_sample must be a dictionary or a list of dictionaries")

        super().__init__()

    def _create_should_modify_matrix(self, number_of_sets_to_generate: int) -> np.ndarray:
        should_modify = np.zeros((self._num_of_samples, number_of_sets_to_generate))

        if not isinstance(self._function_per_sample, Iterable):
            self._function_per_sample = [self._function_per_sample] * self._num_of_samples

        if isinstance(self._function_kwargs_per_sample, dict):
            self._function_kwargs_per_sample = [self._function_kwargs_per_sample] * self._num_of_samples

        if len(self._function_per_sample) != self._num_of_samples:
            raise ValueError(
                f"The number of functions must match the number of samples "
                f"({len(self._function_per_sample)} != {self._num_of_samples})"
            )

        if len(self._function_kwargs_per_sample) != self._num_of_samples:
            raise ValueError(
                f"The number of functions params must match the number of samples "
                f"({len(self._function_kwargs_per_sample)} != {self._num_of_samples})"
            )

        for set_idx in range(number_of_sets_to_generate):
            for sample_idx in range(self._num_of_samples):
                should_modify[sample_idx][set_idx] = \
                    self._function_per_sample[sample_idx](**self._function_kwargs_per_sample[sample_idx])

        return should_modify


class ProbabilityPerSampleLabelsModifier(IidLabelsModifier):

    def __init__(
        self,
        probability_per_label_arr: np.ndarray
    ):
        self._probability_per_label_arr = np.asarray(probability_per_label_arr)

        super().__init__()

    def _create_should_modify_matrix(self, number_of_sets_to_generate: int) -> np.ndarray:
        probability_per_label_arr = self._probability_per_label_arr.reshape(self._num_of_samples, -1)

        should_modify = np.random.rand(self._num_of_samples, number_of_sets_to_generate)
        should_modify = should_modify <= probability_per_label_arr

        return should_modify

    def _calculate_expected_number_of_modified_labels_per_set(self) -> Optional[float]:
        return self._probability_per_label_arr.sum()
