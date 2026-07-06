import numpy as np
import torch
import pandas as pd

def evaluate_model(H, model, loss, data_iter):
    model.eval()
    l_sum, n = 0.0, 0
    with (torch.no_grad()):
        for x, y in data_iter:
            y_pred = model(H, x)
            y_pred = y_pred.view(len(x), -1)
            l = loss(y_pred, y)
            l_sum += l.item() * y.shape[0]
            n += y.shape[0]
        return l_sum / n


def evaluate_metric(model, data_iter, scaler, H, epoch):
    model.eval()
    with ((torch.no_grad())):
        mae, mape, mse = [], [], []
        # result_y, result_y_p = [], []
        # result_y = np.array(result_y)
        # result_y_p = np.array(result_y_p)
        i = 0
        for x, y in data_iter:
            # y = scaler.inverse_transform(y.cpu().numpy()).reshape(-1)
            yy = scaler.inverse_transform(y.cpu().numpy())
            y = yy.reshape(-1)
            # y_pred = scaler.inverse_transform(
            #     model(H, x).view(len(x), -1).cpu().numpy()
            # ).reshape(-1)
            yy_pred = scaler.inverse_transform(
                model(H, x).view(len(x), -1).cpu().numpy())
            y_pred = yy_pred.reshape(-1)
            d = np.abs(y - y_pred)
            mae += d.tolist()
            mape += (d / y).tolist()
            mse += (d**2).tolist()
            y1, yp = [], []
            if i == 0:
                # result_y.append(y.tolist())
                # result_y_p.append(y_pred.tolist())
                result_y = yy
                result_y_p = yy_pred
            else:
                # y1.append(y.tolist())
                # yp.append(y_pred.tolist())
                # result_y += y1
                # result_y_p += yp
                result_y = np.concatenate((result_y,yy),axis=0)
                result_y_p = np.concatenate((result_y_p, yy_pred), axis=0)
            i+=1
            # result_y.append(y.tolist())
            # result_y_p.append(y_pred.tolist())
            # result_y = np.stack((result_y, y), axis=0)
            # result_y_p = np.stack((result_y_p, y_pred), axis=0)
            # result_y = np.concatenate((result_y,y),axis=0)
            # result_y_p = np.concatenate((result_y_p, y_pred), axis=0)
        if epoch >= 0:
            result_y = pd.DataFrame(result_y)
            result_y_p = pd.DataFrame(result_y_p)
            result_y.to_csv("./result/true_"+str(epoch)+".csv", index=False)
            result_y_p.to_csv("./result/pred_" + str(epoch) + ".csv", index=False)
        MAE = np.array(mae).mean()
        MAPE = np.array(mape).mean()
        RMSE = np.sqrt(np.array(mse).mean())
        return MAE, MAPE, RMSE
