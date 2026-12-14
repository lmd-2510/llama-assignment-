
import torch
import torch.nn.functional as F

# change it with respect to the original model
from config import LlamaConfig
from llama import load_pretrained
from tokenizer import Tokenizer

class LlamaZeroShotClassifier(torch.nn.Module):
	def __init__(self, config: LlamaConfig, tokenizer: Tokenizer, label_names: list[str]):
		super(LlamaZeroShotClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# Zero-shot classification does not require updating llama paramters.
		for param in self.llama.parameters():
			param.requires_grad = False
		assert len(label_names) == self.num_labels
		self.tokenizer = tokenizer
		self.label_name_ids = [tokenizer.encode(label, bos=False, eos=False) for label in label_names]


	def forward(self, input_ids):
		# compute the completion probability of each label string
		logits, _ = self.llama(input_ids)
		log_probabilities = F.log_softmax(logits, dim=-1)
		label_probabilities = torch.zeros((log_probabilities.shape[0], self.num_labels), device=log_probabilities.device)
		for i, label_token_ids in enumerate(self.label_name_ids):
			total_log_prob = torch.sum(log_probabilities[:, :, label_token_ids], axis=-1)
			label_probabilities[:, i] = total_log_prob[:, 0]
		return label_probabilities

class LlamaEmbeddingClassifier(torch.nn.Module):
	def __init__(self, config):
		super(LlamaEmbeddingClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# If we use pretrain mode, we freeze Llama parameters.
		for param in self.llama.parameters():
			if config.option == 'pretrain':
				param.requires_grad = False
			elif config.option == 'finetune':
				param.requires_grad = True

		self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
		self.classifier_head = torch.nn.Linear(self.llama.config.dim, self.num_labels)

	def forward(self, input_ids):
		'''
		1) Find the hidden state after the final token of the input sequence
		2) Apply dropout (self.dropout) to the hidden state at training time to mitigate
		   overfitting.
		2) Pass this through the classifier head (self.classifier_head), which will return
		   logits (unnormalized probabilities) over all classes.
		3) Take the log-softmax of the logits and return log-probabilities over all classes.
		'''
		_, hidden_states = self.llama(input_ids)
		last_hidden = hidden_states[:, -1, :]
		last_hidden = self.dropout(last_hidden)
		logits = self.classifier_head(last_hidden)
		return F.log_softmax(logits, dim=-1)


# ======================================================================
# Các bộ phân loại nâng cao
# ======================================================================

def last_token_hidden(hidden_states, input_ids, pad_id):
	'''
	Lấy hidden state ở TOKEN THẬT cuối cùng của mỗi câu (bỏ qua token đệm bên phải).
	Bản gốc lấy vị trí -1, với câu ngắn đó là token đệm.
	'''
	lengths = (input_ids != pad_id).sum(dim=1)
	idx = (lengths - 1).clamp(min=0)
	batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
	return hidden_states[batch_idx, idx]


class LlamaZeroShotClassifierAdvanced(torch.nn.Module):
	'''
	Zero-shot có:
	  - causal mask (giống lúc pretrain)
	  - đọc dự đoán ở token thật cuối cùng (không phải token đệm)
	  - (tuỳ chọn) contextual calibration (Zhao et al., 2021)
	'''
	def __init__(self, config, tokenizer: Tokenizer, label_names: list[str], prompt_suffix: str, calibrate: bool = False):
		super().__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		for param in self.llama.parameters():
			param.requires_grad = False
		self.llama.set_causal(True)
		assert len(label_names) == self.num_labels
		self.tokenizer = tokenizer
		self.pad_id = tokenizer.pad_id
		label_ids = [tokenizer.encode(label, bos=False, eos=False) for label in label_names]
		assert all(len(ids) == 1 for ids in label_ids), "Mỗi nhãn phải là 1 token"
		self.label_ids = [ids[0] for ids in label_ids]
		self.prompt_suffix = prompt_suffix
		self.calibrate = calibrate
		self.cf_logprobs = None  # log-xác suất trên input "rỗng nghĩa", tính 1 lần

	def label_logprobs(self, input_ids):
		_, hidden_states = self.llama(input_ids)
		h = last_token_hidden(hidden_states, input_ids, self.pad_id)
		logits = self.llama.output(h)[:, self.label_ids]           # chỉ giữ điểm của các từ nhãn
		return F.log_softmax(logits.float(), dim=-1)

	@torch.no_grad()
	def content_free_logprobs(self, device):
		'''
		Calibration: đưa các input không mang nghĩa ("N/A", "", "[MASK]") vào cùng prompt
		để đo độ thiên vị sẵn có của mô hình với từng nhãn.
		'''
		texts = [f"{t} {self.prompt_suffix}".strip() for t in ["N/A", "", "[MASK]"]]
		enc = [self.tokenizer.encode(t, bos=True, eos=False) for t in texts]
		L = max(len(e) for e in enc)
		ids = torch.tensor([e + [self.pad_id] * (L - len(e)) for e in enc], device=device)
		probs = self.label_logprobs(ids).exp().mean(dim=0)          # trung bình xác suất
		return torch.log(probs / probs.sum())

	def forward(self, input_ids):
		logp = self.label_logprobs(input_ids)
		if self.calibrate:
			if self.cf_logprobs is None:
				self.cf_logprobs = self.content_free_logprobs(input_ids.device)
			# chia xác suất cho độ thiên vị (= trừ trong không gian log), rồi chuẩn hoá lại
			logp = F.log_softmax(logp - self.cf_logprobs, dim=-1)
		return logp


class LlamaEmbeddingClassifierAdvanced(LlamaEmbeddingClassifier):
	'''Fine-tune như bản gốc nhưng có causal mask + lấy token thật cuối cùng.'''
	def __init__(self, config):
		super().__init__(config)
		for param in self.llama.parameters():
			param.requires_grad = True
		self.llama.set_causal(True)
		self.pad_id = config.pad_id

	def forward(self, input_ids):
		_, hidden_states = self.llama(input_ids)
		h = last_token_hidden(hidden_states, input_ids, self.pad_id)
		logits = self.classifier_head(self.dropout(h))
		return F.log_softmax(logits, dim=-1)


class LlamaPromptFinetuneClassifier(torch.nn.Module):
	'''
	Prompt-based fine-tuning (Gao et al., 2021, LM-BFF):
	  câu + "Is this movie ...? This movie is" -> dùng chính LM head của Llama để chấm
	  các từ nhãn, không thêm lớp phân loại mới -> tận dụng kiến thức đã pretrain.
	'''
	def __init__(self, config):
		super().__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		for param in self.llama.parameters():
			param.requires_grad = True
		self.llama.set_causal(True)
		self.pad_id = config.pad_id
		self.label_ids = config.label_token_ids

	def forward(self, input_ids):
		_, hidden_states = self.llama(input_ids)
		h = last_token_hidden(hidden_states, input_ids, self.pad_id)
		logits = self.llama.output(h)[:, self.label_ids]
		return F.log_softmax(logits, dim=-1)
