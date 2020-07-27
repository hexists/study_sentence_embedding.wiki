```
가감없이 진행된 내용을 정리해보고자 함
```

### code

- https://github.com/hexists/study_sentence_embedding/tree/master/manhattan_model


### 목표

- CNN으로 STS 학습하기
- pytorch를 이용하고자 함


### 히스토리
- [CNN Classification](https://github.com/Shawn1993/cnn-text-classification-pytorch)을 base 코드로 개발했고    
  이걸 이용해서 Manhattan distance를 계산하는 부분을 개발했는데, distance가 0만 나오고 계산이 안됨
  - 대략 이런 모델임
    ```
    encoded_a = cnn(input_a)
    encoded_b = cnn(input_b)
    out_score = mahattan_distance(encoded_a, encoded_b)
    ```
  - 이게 잘 안되니, mahattan lstm으로 문제를 해결해보려고 함, 이게 잘되면 다시 cnn으로 해봐야지

- Manhattan-LSTM의 base code는 [fionn-mac/Manhattan-LSTM](https://github.com/fionn-mac/Manhattan-LSTM)
  - 여기 있는 코드를 실행해보는 것부터 시작
  - 일단, 여기에 있는 코드를 실행하면 오류가 남  
    hidden의 shape이 맞지 않아 오류가 나는 것인데, 이 부분을 문서 보고 수정했음, [link](https://pytorch.org/docs/master/generated/torch.nn.LSTM.html)
    ```
    -        result = torch.zeros(2, 1, batch_size, self.hidden_size)
    +        result = torch.zeros(1, batch_size, self.hidden_size), torch.zeros(1, batch_size, self.hidden_size)
    ```
  - pytorch lstm input shape(1.15.x)
    ```
    Inputs: input, (h_0, c_0)

    input of shape (seq_len, batch, input_size)
    h_0 of shape (num_layers * num_directions, batch, hidden_size)
    c_0 of shape (num_layers * num_directions, batch, hidden_size)
    ```
  - 이렇게 바꿔주고 실행하면 quora.tsv, SICK.tsv에 대해 잘 동작함
  - 실행하면서 확인한 것은 score를 계산하기 위한 입력이 (batch, hidden)이라는 것(알고 있었지만, 확인했음)

- 다시, Manhattan CNN으로
  - 현재 상황은 아래와 같은 오류가 발생하는 상황
    ```
    Traceback (most recent call last):
      File "main.py", line 143, in <module>
        train.train(train_iter, dev_iter, siamese, args)
      File "/data1/users/daniellee/pytorch/cnn-text-classification-pytorch-sts/train.py", line 48, in train
        loss.backward()
      File "/data1/users/daniellee/pytorch/.venv/lib/python3.6/site-packages/torch/tensor.py", line 195, in backward
        torch.autograd.backward(self, gradient, retain_graph, create_graph)
      File "/data1/users/daniellee/pytorch/.venv/lib/python3.6/site-packages/torch/autograd/__init__.py", line 99, in backward
        allow_unreachable=True)  # allow_unreachable flag
    RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.cuda.FloatTensor [64]], which is output 0 of ExpBackward, is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True).
    ```
  - 열심히 구글링하는 중, 모델의 어떤 부분에서 inplace operation이 잘못되어 있는 것 같은데 말이지...
    - https://www.facebook.com/groups/PyTorchKR/permalink/1355514131254931/

  - forword에 있는 score에 0.5를 곱하는 부분이 따로 있었는데, 이걸 하나로 바꾸니 위 오류가 사라짐
    ```
    ...
    similarity_score = self.exponent_neg_manhattan_distance(encoded_a, encoded_b)
    similarity_score *= 0.5

    =>

    similarity_score = 0.5 * self.exponent_neg_manhattan_distance(encoded_a, encoded_b)
    ```
  - 잘 실행되는데, loss가 안 떨어짐
    - 원인이 뭘까? 여러 방면으로 의심해보는 중
    - 일단, embedding이 별로라 그런가 싶어서 google word2vec을 적용해봤음 => 잘 안됨
    - 고수의 도움을 받아, 몇가지 점검중
      - transpose inplace, zero_grad() 위치: 문제가 없음
      - lr 조정: 0.001 => 0.0001

  - backward 부터 확인
    - plot code, model.named_parameters()를 통해 weights에 변화가 있는지 확인: 변화하고 있음
    - 추가로 gradient clipping을 적용해봤으나 변화 없음

- MaLSTM 코드에 MaCNN 코드를 더해서 실행
  - (지금보니) loss가 매우 매우 높음, MaLSTM도 그런지 다시 확인 필요
    - MaLSTM을 다시 돌려보니, loss가 높긴 하지만 떨어짐, MaCNN은 ~안 떨어지던데... ???~ 떨어짐
  - loss는 높지만, accuracy는 높게 나옴 ??? 기본 acc가 높은 편
  - 이 코드가 어느정도 잘된다면, 기존에 MaCNN(실패했던 코드)에 데이터 처리 부분의 문제가 있을 것으로 의심중, 의심이 맞는 것 같음
  - 일단, 실험을 더 해 본 결과, LSTM을 사용했을 때보다야 loss가 안 떨어지지만, CNN을 사용했을 때도 loss가 떨어짐  
    즉, loss는 떨어짐
  - 그리고, 이걸 실험하기 전에 fc 50으로 ref code의 dim과 동일한 사이즈를 맞춰서 실행했음, 안할때보다 잘 됨
  - 여기까지의 결과를 정리하고, next를 잡아볼 필요가 있음

### 참조

- [CNN Classification](https://github.com/Shawn1993/cnn-text-classification-pytorch)
- [Semeval 2017](http://alt.qcri.org/semeval2017/task1/index.php?id=data-and-tools)
- [anantm95/Semantic-Textual-Similarity](https://github.com/anantm95/Semantic-Textual-Similarity/tree/master/code)
- [fionn-mac/Manhattan-LSTM](https://github.com/fionn-mac/Manhattan-LSTM)
- [sts-wiki](http://ixa2.si.ehu.es/stswiki/index.php/Main_Page)

