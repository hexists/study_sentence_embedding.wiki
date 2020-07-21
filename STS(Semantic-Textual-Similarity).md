```
가감없이 진행된 내용을 정리해보고자 함
```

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

### 참조

- [CNN Classification](https://github.com/Shawn1993/cnn-text-classification-pytorch)
- [Semeval 2017](http://alt.qcri.org/semeval2017/task1/index.php?id=data-and-tools)
- [anantm95/Semantic-Textual-Similarity](https://github.com/anantm95/Semantic-Textual-Similarity/tree/master/code)
- [fionn-mac/Manhattan-LSTM](https://github.com/fionn-mac/Manhattan-LSTM)
- [sts-wiki](http://ixa2.si.ehu.es/stswiki/index.php/Main_Page)

