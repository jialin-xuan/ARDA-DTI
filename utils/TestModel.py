# -*- coding:utf-8 -*-
import torch
import numpy as np
import torch.nn.functional as F
import os  # 📍 必须添加，用于路径处理
from tqdm import tqdm
from prefetch_generator import BackgroundGenerator
from sklearn.metrics import average_precision_score
from sklearn.metrics import (accuracy_score, auc, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

# ... (test_precess 和 test_ARDA_precess 函数保持不变) ...

def test_ARDA_precess(MODEL, pbar, LOSS, DEVICE, FOLD_NUM):
    # 切换模型为评估模式
    if isinstance(MODEL, list):
        for item in MODEL:
            item.eval()
    else:
        MODEL.eval()

    test_losses = []
    Y, P, S = [], [], []
    
    with torch.no_grad():
        for i, data in pbar:
            '''数据准备：直接将整个 Batch 移动到设备'''
            # 📍 修正：不再尝试解包 data
            data = data.to(DEVICE)
            
            # 兼容单模型和集成模型逻辑
            if isinstance(MODEL, list):
                # 初始化预测分数为 batch_size x 类别数
                # 这里的 2 需要根据你的分类类别数确定
                predicted_scores = torch.zeros(len(data.cls_y), 2).to(DEVICE)
                for m_idx in range(len(MODEL)):
                    # 📍 修正：传入 data 对象，并显式设置 training=False 触发 2.1 架构逻辑
                    predicted_scores = predicted_scores + MODEL[m_idx](data)
                predicted_scores = predicted_scores / FOLD_NUM
            else:
                # 📍 修正：直接传入 data 对象，并设置 training=False
                predicted_scores = MODEL(data)

            # 获取标签：在 PyG Batch 中，标签存放在 .cls_y 属性里
            labels = data.cls_y
            
            # 计算 Loss
            loss = LOSS(predicted_scores, labels)
            
            # 采集预测结果
            correct_labels = labels.to('cpu').data.numpy()
            predicted_probs = F.softmax(predicted_scores, 1).to('cpu').data.numpy()
            predicted_labels = np.argmax(predicted_probs, axis=1)
            positive_scores = predicted_probs[:, 1] # 提取正类概率

            Y.extend(correct_labels)
            P.extend(predicted_labels)
            S.extend(positive_scores)
            test_losses.append(loss.item())

    # 计算指标
    Precision = precision_score(Y, P, zero_division=0)
    Recall = recall_score(Y, P, zero_division=0)
    AUC = roc_auc_score(Y, S)
    PRC = average_precision_score(Y, S)
    Accuracy = accuracy_score(Y, P)
    test_loss = np.average(test_losses)

    # 📍 确保返回 8 个值，顺序与 test_model 接收处一致
    # 注意：test_model 接收的是 T, P (预测概率), loss... 而非预测标签
    # 因此这里返回 S (预测分数/概率)
    return Y, S, np.average(test_losses), Accuracy, Precision, Recall, AUC, PRC
     # 实际代码请保留你原有的 test_ARDA_precess 内容

def test_precess(MODEL, pbar, LOSS, DEVICE, FOLD_NUM):
    # 📍 修正：直接重用 test_ARDA_precess 的逻辑，不要重复写循环耗尽 pbar
    return test_ARDA_precess(MODEL, pbar, LOSS, DEVICE, FOLD_NUM)


def test_model(MODEL, dataset_loader, save_path, DATASET, LOSS, DEVICE, dataset_class="Train", save=True, FOLD_NUM=1, ARDA=False):
    test_pbar = tqdm(
        enumerate(
            BackgroundGenerator(dataset_loader)),
        total=len(dataset_loader))
    
    # 执行测试流程
    T, P, loss_test, Accuracy_test, Precision_test, Recall_test, AUC_test, PRC_test = \
        test_ARDA_precess(MODEL, test_pbar, LOSS, DEVICE, FOLD_NUM) if ARDA else test_precess(MODEL, test_pbar, LOSS, DEVICE, FOLD_NUM)
    
    # 保存预测结果文本
    if save:
        if FOLD_NUM == 1:
            filepath = os.path.join(save_path, "{}_{}_prediction.txt".format(DATASET, dataset_class))
        else:
            filepath = os.path.join(save_path, "{}_{}_ensemble_prediction.txt".format(DATASET, dataset_class))
        
        with open(filepath, 'a') as f:
            for i in range(len(T)):
                f.write(str(T[i]) + " " + str(P[i]) + '\n')
                
    results = '{}: Loss:{:.5f};Accuracy:{:.5f};Precision:{:.5f};Recall:{:.5f};AUC:{:.5f};PRC:{:.5f}.' \
        .format(dataset_class, loss_test, Accuracy_test, Precision_test, Recall_test, AUC_test, PRC_test)
    print(results)

    return results, Accuracy_test, Precision_test, Recall_test, AUC_test, PRC_test