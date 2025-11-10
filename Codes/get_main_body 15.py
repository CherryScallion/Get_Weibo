import requests
from urllib import parse
from parse_html import get_dataframe_from_html_text
import logging
from rich.progress import track
import pandas as pd
import datetime
from dateutil.relativedelta import relativedelta
import time

logging.basicConfig(level=logging.INFO)

def get_the_main_body_response(q, kind, p, cookie, timescope="2024-01-01-0:2024-01-15-0"):
    kind_params_url = {  
        "综合": [  
            {"q": q, "Refer": "weibo_weibo", "page": p},  
            "https://s.weibo.com/weibo",  
        ],  
        "实时": [  
            {  
                "q": q,  
                "rd": "realtime",  
                "tw": "realtime",  
                "Refer": "realtime_realtime",  
                "page": p,  
            },  
            "https://s.weibo.com/realtime",  
        ],  
        "热门": [  
            {  
                "q": q,  
                "xsort": "hot",  
                "suball": "1",  
                "tw": "hotweibo",  
                "Refer": "realtime_hot",  
                "page": p,  
            },  
            "https://s.weibo.com/hot",  
        ],  
        "高级": [  
            {  
                "q": q,   
                "scope":"ori",
                "suball": "1",  
                "timescope": f"custom:{timescope}",  
                "Refer": "g",  
                "page": p,  
            },  
            "https://s.weibo.com/weibo",  
        ],  
    }  

    params, url = kind_params_url[kind]
    headers = {
    "authority": "s.weibo.com",
    "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
    "accept-language": "zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6",
    "cache-control": "max-age=0",
    "referer": url + "?" + parse.urlencode(params).replace(
        f'&page={params["page"]}', f'&page={int(params["page"]) - 1}'
    ),
    "sec-ch-ua": '"Chromium";v="116", "Not)A;Brand";v="24", "Microsoft Edge";v="116"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "document",
    "sec-fetch-mode": "navigate",
    "sec-fetch-site": "same-origin",
    "sec-fetch-user": "?1",
    "upgrade-insecure-requests": "1",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36 Edg/116.0.1938.69",
    "cookie": cookie,
    }
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=30)
        response.raise_for_status()  
        return response
    except requests.exceptions.RequestException as e:
        logging.error(f"Request error: {e}")
        raise

def get_all_main_body(q, kind, cookie, timescope=None):
    data_list = []
    total_page = 0
    try:
        resp = get_the_main_body_response(q, kind, 1, cookie, timescope)
        html_text = resp.text
        data, total_page = get_dataframe_from_html_text(html_text)
        data_list.append(data)
        logging.info(f"Topic: {q}, Type: {kind}, Parse successful, total {total_page:2d} pages, starting parsing...")

        for current_page in track(range(2, total_page + 1), description="Parsing..."):
            html_text = get_the_main_body_response(q, kind, current_page, cookie, timescope).text
            data, total_page = get_dataframe_from_html_text(html_text)
            data_list.append(data)

        data = pd.concat(data_list).reset_index(drop=True)
        logging.info(f"Topic: {q}, Type: {kind}, {total_page:2d} pages, parsing complete!")
        return data
    except Exception as e:
        logging.warning(f"Page parsing failed, please check your cookie! Error: {e}")
        raise ValueError("Page parsing failed, please check your cookie!")

def save_data_to_csv(data, file_path):
    try:
        data.to_csv(file_path, encoding="utf_8_sig", index=False)
        logging.info(f"Data successfully saved to {file_path}")
    except Exception as e:
        logging.error(f"Error saving data to CSV file: {e}")

def generate_fortnightly_timescopes(start_date, end_date):
    timescopes = []
    current_date = start_date

    while current_date < end_date:
        end_current_period = current_date + datetime.timedelta(days=15 - 1)
        if end_current_period > end_date:
            end_current_period = end_date
        
        start_time = current_date.strftime("%Y-%m-%d-%H")
        end_time = end_current_period.strftime("%Y-%m-%d-%H")
        timescopes.append(f"{start_time}:{end_time}")
        
        current_date = end_current_period + datetime.timedelta(days=1)
    
    return timescopes

if __name__ == "__main__":
    q = "YOUR_SEARCH_QUERY"
    kind = "高级"
    cookie = "YOUR_COOKIE"
    start_date = datetime.datetime(2024, 1, 1, 0, 0)
    end_date = datetime.datetime(2024, 12, 31, 0, 0)

    fortnightly_timescopes = generate_fortnightly_timescopes(start_date, end_date)

    for timescope in fortnightly_timescopes:
        try:
            logging.info(f"Start crawling time range: {timescope}")
            data = get_all_main_body(q, kind, cookie, timescope)
            
            start_time, end_time = timescope.split(":")
            start_date_str = start_time.split("-")[0] + start_time.split("-")[1] + start_time.split("-")[2]
            end_date_str = end_time.split("-")[0] + end_time.split("-")[1] + end_time.split("-")[2]
            file_name = f"output_{start_date_str}_{end_date_str}.csv"
            output_file = "YOUR_OUTPUT_PATH"
            
            save_data_to_csv(data, output_file)
            
            time.sleep(25)
        except Exception as e:
            logging.error(f"Error crawling time range {timescope}: {e}")
            continue