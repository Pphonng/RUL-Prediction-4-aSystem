# RUL-Prediction-4-aSystem
Dự đoán thời gian hữu dụng còn lại của một hệ thống, cốt lõi vai trò của mô hình này là giúp dự đoán máy lỗi trong tương lai bằng các biểu hiện ở hiện tại để bảo trì kịp thời trước khi lỗi xảy ra.
# How to Prepare data?
**syntax:**

    # Tiền xử lý cho từng tập đơn lẻ:
        python -m src.features --dataset FD001
        python -m src.features --dataset FD003
        python -m src.features --dataset FD002
        python -m src.features --dataset FD004
        python -m src.features --dataset ALL
# How to Train?
**syntax:**

        python -m src.train --dataset FD001 --model xgboost
        python -m src.train --dataset FD001 --model cnn_lstm --epochs 35 --batch_size 64
        python -m src.train --dataset FD003 --model cnn_lstm --epochs 40 --batch_size 64
        python -m src.train --dataset ALL --model cnn_lstm --epochs 45 --batch_size 128 --sequence_length 15

# Evaluation?
**syntax:**

    # Đánh giá checkpoint mô hình trên tập test tương ứng:
        python -m src.evaluate --dataset FD001 --model cnn_lstm
        python -m src.evaluate --dataset FD003 --model cnn_lstm

    # Đánh giá năng lực của Universal Model trên từng tập test độc lập:
        python -m src.evaluate --dataset ALL --model cnn_lstm --test_on FD001
        python -m src.evaluate --dataset ALL --model cnn_lstm --test_on FD002
        python -m src.evaluate --dataset ALL --model cnn_lstm --test_on FD003
        python -m src.evaluate --dataset ALL --model cnn_lstm --test_on FD004
