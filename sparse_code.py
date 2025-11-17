import numpy as np
from utils import klimaps
from scipy import stats

class Sparse_code(object): 
	"""docstring for Sparse_code"""
	def __init__(self):
		super(Sparse_code, self).__init__()


    

	def klimaps_classify_learned_dict(self, dataset, dictionaries, method='mode', verbose=True):
		''' Klimaps classification for the learned dictionary

		Computes Sparse codes (alpha) for all the patches of a subjects, given dictionaries and returns the IDs

			Arguments:
			dataset: dataset object
			dictionaries: an object of class Dictionary
			method: 'mode'
		'''

		Y_all = dataset.test_lda
		n_patches = dataset.n_patch

		n_imgs = int(Y_all.shape[1]/n_patches)

		errors_d = []

		W = dataset.P

		for i in range(n_imgs):
			if i==0:
				lbls = dataset.labels_test[i*n_patches]
			else:
				lbls = np.append(lbls, dataset.labels_test[i*n_patches])

		IDs = np.zeros([n_imgs,1])


		for s in range(n_imgs):		# for all images
            
			#consider all the patches for the current test image
			Y = Y_all[:, s*n_patches : s*n_patches + n_patches]
            
			k = dictionaries.k
			D = dictionaries.learned_dict
			Dinv = dictionaries.inv_dict

			for ns in range(dataset.num_sbj):
				for a in range(k):
					if a==0 and ns==0:
						labels_gallery = dataset.labels_gallery[ns*n_patches + a]
					else:
						labels_gallery = np.append(labels_gallery, dataset.labels_gallery[ns*n_patches + a])

			IDsupp = []
			for p in range(n_patches):		#for all patches

				y = Y[:,p]
				alpha = klimaps(y, D, Dinv, k, 1)
				alpha_bool = np.array(alpha, dtype=bool)
				IDsupp.append(labels_gallery[alpha_bool])
            
			IDsupp = np.squeeze(np.concatenate(IDsupp))

			if method == 'mode':
				# ID = stats.mode(IDsupp).mode[0].astype(int)
				mode_result = stats.mode(IDsupp, keepdims=True)  # giữ dạng array
				ID = int(mode_result.mode[0])
				IDs[s] = ID

			if verbose:
				print('\nReal ID:      ' + str(int(lbls[s])) + ' Corresponding to: ' + dataset.subjects[lbls[s]][0])
				print('Recovered ID: ' + str(ID) + ' Corresponding to: ' + dataset.subjects[ID][0])

		return IDs
    
    
# import numpy as np
# from scipy import stats
# from utils import klimaps  # như bạn đã dùng

# class Sparse_code(object):
#     """Class cho Sparse‑subdictionary learning & classification theo SSD‑face_recognition."""
#     def __init__(self):
#         super(Sparse_code, self).__init__()
#         # có thể lưu các tham số chung nếu cần

#     def train_dictionary(self, X: np.ndarray, y: np.ndarray, iterations: int = 5, verbose: bool = True):
#         """
#         Huấn luyện dictionary từ dữ liệu X, nhãn y.
#         X: shape (n_samples, n_features)
#         y: shape (n_samples,)
#         iterations: số lần lặp học (giả lập)
#         """
#         # Ví dụ đơn giản: bạn có thể thay bằng thuật toán thực của SSLD nếu muốn
#         unique_labels = np.unique(y)
#         k = len(unique_labels)
#         # Gán mỗi label thành 1 atom cho dictionary (đơn giản)
#         # Lấy trung bình các mẫu mỗi label làm atom
#         atoms = []
#         for lab in unique_labels:
#             atoms.append(np.mean(X[y == lab], axis=0))
#         D = np.vstack(atoms).T  # shape (n_features, k)
#         # Tính pseudo-inverse
#         Dinv = np.linalg.pinv(D)
#         if verbose:
#             print(f"[train_dictionary] learned {k} atoms for {len(unique_labels)} classes")

#         # Tạo object dictionary (simple struct)
#         class Dictionary:
#             pass
#         dict_obj = Dictionary()
#         dict_obj.k = k
#         dict_obj.learned_dict = D
#         dict_obj.inv_dict = Dinv
#         dict_obj.label_map = {i: lab for i, lab in enumerate(unique_labels)}
#         dict_obj.labels = unique_labels
#         return dict_obj

#     def klimaps_classify_learned_dict(self, dataset, dictionaries, method='mode', verbose=True):
#         ''' Klimaps classification for the learned dictionary

#         Computes Sparse codes (alpha) for all the patches of a subjects, given dictionaries and returns the IDs

#             Arguments:
#             dataset: dataset object
#             dictionaries: an object of class Dictionary
#             method: 'mode'
#         '''

#         Y_all = dataset.test_lda
#         n_patches = dataset.n_patch

#         n_imgs = int(Y_all.shape[1]/n_patches)

#         errors_d = []

#         W = dataset.P

#         for i in range(n_imgs):
#             if i==0:
#                 lbls = dataset.labels_test[i*n_patches]
#             else:
#                 lbls = np.append(lbls, dataset.labels_test[i*n_patches])

#         IDs = np.zeros([n_imgs,1])


#         for s in range(n_imgs):		# for all images
            
#             #consider all the patches for the current test image
#             Y = Y_all[:, s*n_patches : s*n_patches + n_patches]
            
#             k = dictionaries.k
#             D = dictionaries.learned_dict
#             Dinv = dictionaries.inv_dict

#             for ns in range(dataset.num_sbj):
#                 for a in range(k):
#                     if a==0 and ns==0:
#                         labels_gallery = dataset.labels_gallery[ns*n_patches + a]
#                     else:
#                         labels_gallery = np.append(labels_gallery, dataset.labels_gallery[ns*n_patches + a])

#             # labels_gallery = np.array(dataset.labels_gallery)

#             IDsupp = []
#             for p in range(n_patches):		#for all patches

#                 y = Y[:,p]
#                 alpha = klimaps(y, D, Dinv, k, 1)
#                 alpha_bool = np.array(alpha, dtype=bool)
#                 IDsupp.append(labels_gallery[alpha_bool])
            
#             IDsupp = np.squeeze(np.concatenate(IDsupp))

#             if method == 'mode':
#                 # ID = stats.mode(IDsupp).mode[0].astype(int)
#                 mode_result = stats.mode(IDsupp, keepdims=True)  # giữ dạng array
#                 ID = int(mode_result.mode[0])
#                 IDs[s] = ID

#             if verbose:
#                 print('\nReal ID:      ' + str(int(lbls[s])) + ' Corresponding to: ' + dataset.subjects[lbls[s]][0])
#                 print('Recovered ID: ' + str(ID) + ' Corresponding to: ' + dataset.subjects[ID][0])

#         return IDs
