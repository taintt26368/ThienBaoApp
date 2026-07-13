# He thong ho tro ra quyet dinh dau tu chung khoan

## Chuc nang

- Tai du lieu moi nhat co san tu Yahoo Finance.
- Phan tich SMA, EMA, RSI, MACD, Bollinger Bands, ATR va khoi luong.
- So sanh Logistic Regression, Random Forest va HistGradientBoosting.
- Du bao kha nang loi nhuan 5 phien vuot chi phi giao dich.
- Khuyen nghi MUA, GIU hoac BAN kem ly do.
- Danh gia bien dong, VaR, CVaR, Sharpe, Sortino va muc sut giam.
- Backtest tren tap kiem tra, co phi, do truot gia va tri hoan tin hieu mot phien.
- Luu du lieu tam de su dung khi Yahoo Finance bi gian doan.

## Cai dat bang Anaconda

Khuyen nghi Python 3.11 hoac 3.12.

```bat
conda create -n dss_chungkhoan python=3.11 -y
conda activate dss_chungkhoan
cd /d "DUONG_DAN_DEN_THU_MUC_DU_AN"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Co the chay `CAI_DAT.bat` de cai thu vien va `CHAY_UNG_DUNG.bat` de mo phan mem.

Trong Spyder, chon trinh thong dich cua moi truong `dss_chungkhoan`. Khong chay
`app.py` bang nut Run File. Streamlit phai duoc khoi dong bang lenh tren.

## Cach nhap ma

- Viet Nam: nhap `FPT`, `VCB`, `HPG` va giu tuy chon tu dong them `.VN`.
- Ma day du: nhap `FPT.VN` va bo tuy chon tu dong neu can.
- Quoc te: nhap `AAPL`, `MSFT` va bo tuy chon tu dong them `.VN`.
- Chi so: nhap ma Yahoo bat dau bang `^` va bo tuy chon tu dong.

## Phuong phap

Nhan tang bang 1 khi loi nhuan 5 phien tuong lai lon hon tong phi va do truot
gia cua ca luot mua va luot ban.
Du lieu duoc chia theo thu tu thoi gian: 70% phat trien, 15% xac thuc va 15%
kiem tra. Co khoang cach loai tru 5 phien tai ranh gioi de tranh nhan tuong lai
ro ri sang tap truoc. Mo hinh duoc chon tren tap xac thuc, sau do danh gia mot
lan tren tap kiem tra.

Backtest chi chay tren tap kiem tra. Tin hieu tai dong cua phien hien tai duoc
ap dung tu phien ke tiep. MUA mo vi the nam giu co phieu, BAN thoat ve tien mat,
GIU duy tri vi the hien tai. He thong khong mo vi the ban khong.

## Kiem thu

```bat
python -m unittest discover -s tests -p "test_*.py"
python -m compileall app.py config.py market_data.py technical_model.py backtest_service.py tests
```

Kiem thu khong ket noi Internet ma dung chuoi gia gia lap co dinh chi de kiem
tra thuat toan. Du lieu gia lap khong duoc dung tren giao dien hoac de bao cao
hieu nang dau tu.

## Gioi han

yfinance khong phai API chinh thuc cua Yahoo va chi phu hop cho nghien cuu, su
dung ca nhan. Du lieu co the tre hoac thieu tuy thi truong. Ket qua hoc may va
backtest qua khu khong bao dam loi nhuan tuong lai. Phan mem khong dat lenh va
khong thay the tu van cua nguoi co chuyen mon duoc cap phep.

Nguon:

- https://github.com/ranaroussi/yfinance
- https://help.yahoo.com/kb/SLN2310.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
