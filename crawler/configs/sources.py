SOURCES = [

    {
        "name": "vnexpress",

        "domain": "https://vnexpress.net",

        "parser": "vnexpress",

        "categories": [

            {
                "name": "business",
                "url": "https://vnexpress.net/kinh-doanh"
            },

            {
                "name": "sports",
                "url": "https://vnexpress.net/the-thao"
            },

            {
                "name": "education",
                "url": "https://vnexpress.net/giao-duc"
            },

            {
                "name": "health",
                "url": "https://vnexpress.net/suc-khoe"
            },

            {
                "name": "world",
                "url": "https://vnexpress.net/the-gioi"
            },

            {
                "name": "science",
                "url": "https://vnexpress.net/khoa-hoc"
            }

        ]
    },


    {
        "name": "vietnamnet",

        "domain": "https://vietnamnet.vn",

        "parser": "vietnamnet",

        "categories": [

            {
                "name": "business",
                "url": "https://vietnamnet.vn/kinh-doanh"
            },


            {
                "name": "sports",
                "url": "https://vietnamnet.vn/the-thao"
            },


            {
                "name": "education",
                "url": "https://vietnamnet.vn/giao-duc"
            },


            {
                "name": "health",
                "url": "https://vietnamnet.vn/suc-khoe"
            }

        ]
    },


    {
        "name": "thanhnien",

        "domain": "https://thanhnien.vn",

        "parser": "thanhnien",

        "categories": [

            {
                "name": "sports",
                "url": "https://thanhnien.vn/the-thao.htm"
            },


            {
                "name": "education",
                "url": "https://thanhnien.vn/giao-duc.htm"
            },


            {
                "name": "health",
                "url": "https://thanhnien.vn/suc-khoe.htm"
            },


            {
                "name": "world",
                "url": "https://thanhnien.vn/the-gioi.htm"
            }

        ]
    },


    {
        "name": "tuoitre",

        "domain": "https://tuoitre.vn",

        "parser": "tuoitre",

        "categories": [

            {
                "name": "sports",
                "url": "https://tuoitre.vn/the-thao.htm"
            },


            {
                "name": "education",
                "url": "https://tuoitre.vn/giao-duc.htm"
            },


            {
                "name": "business",
                "url": "https://tuoitre.vn/kinh-doanh.htm"
            }

        ]
    },


    {
        "name": "dantri",

        "domain": "https://dantri.com.vn",

        "parser": "dantri",

        "categories": [

            {
                "name": "business",
                "url": "https://dantri.com.vn/kinh-doanh.htm"
            },


            {
                "name": "sports",
                "url": "https://dantri.com.vn/the-thao.htm"
            },


            {
                "name": "education",
                "url": "https://dantri.com.vn/giao-duc-huong-nghiep.htm"
            },


            {
                "name": "health",
                "url": "https://dantri.com.vn/suc-khoe.htm"
            }

        ]
    }

]

CATEGORY_SOURCES = SOURCES

__all__ = ["SOURCES", "CATEGORY_SOURCES"]